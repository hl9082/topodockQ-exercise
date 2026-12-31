"""Parse full PDBbind structures and cache heavy-atom coordinates.

This is step 2 of milestone 1.

The parser reads protein coordinates only from ``<pdb_id>_protein.pdb``. It
never uses pocket files, so cached coordinates remain suitable for distance
cutoffs up to 75 Angstroms. Ligands are read from the first available file in
the order MOL2, SDF, then PDB.

Running this module writes one compressed NumPy archive per refined complex to
``data/2007/parsed_cache/`` and a ``quality_report.csv`` with atom counts,
distance checks, and any parse failures. Quality warnings do not discard a
successfully parsed complex.

If nothing is printed, then the parsing is successful.
"""

import csv
import math
import re
from pathlib import Path
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "2007"
REFINED_DIR = DATA_DIR / "refined"
CACHE_DIR = DATA_DIR / "parsed_cache"
QUALITY_REPORT_PATH = CACHE_DIR / "quality_report.csv"

EXPECTED_COMPLEX_COUNT = 1300
PROTEIN_ELEMENTS = ("C", "N", "O", "S")
LIGAND_ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I")
PROTEIN_ELEMENT_SET = frozenset(PROTEIN_ELEMENTS)
LIGAND_ELEMENT_SET = frozenset(LIGAND_ELEMENTS)
MIN_INTERATOMIC_DISTANCE_ANGSTROM = 0.8
MAX_LIGAND_CENTROID_TO_PROTEIN_COM_ANGSTROM = 75.0
ATOMIC_MASSES = {"C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06}
PDB_ID_PATTERN = re.compile(r"[a-z0-9]{4}")

PERIODIC_TABLE_SYMBOLS = frozenset(
    """
    H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni
    Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I
    Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt
    Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr
    Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
    """.split()
)

MOL2_TYPE_TO_ELEMENT = {
    "C.1": "C",
    "C.2": "C",
    "C.3": "C",
    "C.ar": "C",
    "C.cat": "C",
    "N.1": "N",
    "N.2": "N",
    "N.3": "N",
    "N.4": "N",
    "N.am": "N",
    "N.ar": "N",
    "N.pl3": "N",
    "O.2": "O",
    "O.3": "O",
    "O.co2": "O",
    "P.3": "P",
    "S.2": "S",
    "S.3": "S",
    "S.o": "S",
    "S.o2": "S",
    "F": "F",
    "Cl": "Cl",
    "Br": "Br",
    "I": "I",
    "H": "H",
    "Du": "Du",
    "LP": "LP",
}

REPORT_FIELDS = [
    "pdb_id",
    "status",
    "protein_atom_count",
    "ligand_atom_count",
]
REPORT_FIELDS.extend(
    f"protein_{element}_atoms" for element in PROTEIN_ELEMENTS
)
REPORT_FIELDS.extend(f"ligand_{element}_atoms" for element in LIGAND_ELEMENTS)
REPORT_FIELDS.extend(
    [
        "min_interatomic_distance_angstrom",
        "ligand_centroid_to_protein_com_angstrom",
        "issues",
        "parse_error",
    ]
)


class PDBAtom(NamedTuple):
    """A parsed PDB atom record.

    Attributes:
        coordinates: Cartesian coordinates in Angstroms.
        element: Normalized chemical element symbol.
        occupancy: PDB occupancy value, used to resolve alternate locations.
        alternate_location: The PDB altLoc character, or an empty string.
        residue_key: Residue identity used to group alternate atom locations.
        atom_name: Atom name used to group alternate atom locations.
    """

    coordinates: Tuple[float, float, float]
    element: str
    occupancy: float
    alternate_location: str
    residue_key: Tuple[str, str, str, str]
    atom_name: str


def normalize_element(symbol: str) -> str:
    """Normalize a chemical element symbol to conventional capitalization.

    Args:
        symbol: An element symbol read from a structure file.

    Returns:
        The normalized symbol, such as ``C``, ``Cl``, or ``Br``.

    Raises:
        ValueError: If ``symbol`` is empty.
    """
    value = symbol.strip()
    if not value:
        raise ValueError("Empty element symbol")
    return value[0].upper() + value[1:].lower()


def infer_pdb_element(atom_name_field: str) -> str:
    """Infer an element from a PDB atom-name field when columns 77-78 are blank.

    PDB alignment distinguishes one-letter elements from two-letter symbols.
    Leading atom-name digits and legacy locator characters are removed before
    inference, while the original field alignment is retained to distinguish
    names such as `` CA `` (carbon) and ``FE  `` (iron).

    Args:
        atom_name_field: The four-character PDB atom-name field.

    Returns:
        A normalized element symbol.

    Raises:
        ValueError: If no element can be inferred from the atom name.
    """
    begins_with_padding = bool(atom_name_field[:1].isspace())
    first_nonpadding = atom_name_field.lstrip(" ")
    has_leading_locator = bool(
        first_nonpadding and first_nonpadding[0] in "0123456789*'\""
    )
    name = atom_name_field.lstrip(" 0123456789*'\"")
    if not name or not name[0].isalpha():
        raise ValueError(f"Cannot infer element from atom name {atom_name_field!r}")

    first = normalize_element(name[0])
    if begins_with_padding or has_leading_locator:
        return first

    if len(name) > 1 and name[1].isalpha():
        two_letter = normalize_element(name[:2])
        if two_letter in PERIODIC_TABLE_SYMBOLS:
            return two_letter
    return first


def parse_pdb_atoms(
    path: Path, record_types: Sequence[str], allowed_elements: FrozenSet[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Parse selected heavy atoms from PDB ATOM/HETATM records.

    Only the first model is read. Alternate atoms are reduced per residue and
    atom name: blank altLoc takes precedence, then ``A``, then the highest
    occupancy among remaining alternate locations.

    Args:
        path: PDB file to parse.
        record_types: Record names eligible for parsing, such as ``("ATOM",)``.
        allowed_elements: Elements to retain after alternate-location handling.

    Returns:
        A pair containing an ``(N, 3)`` float coordinate array and an ``(N,)``
        Unicode element array.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If an eligible atom record has invalid fields or coordinates.
    """
    atoms = []
    inside_first_model = True
    saw_model = False

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = line[0:6].strip()
            if record == "MODEL":
                if saw_model:
                    break
                saw_model = True
                inside_first_model = True
                continue
            if record == "ENDMDL" and saw_model:
                break
            if not inside_first_model or record not in record_types:
                continue
            if len(line) < 54:
                raise ValueError(
                    f"Truncated PDB atom record at {path}:{line_number}"
                )

            try:
                coordinates = tuple(
                    float(line[start : start + 8])
                    for start in (30, 38, 46)
                )
                occupancy_text = line[54:60].strip()
                occupancy = float(occupancy_text) if occupancy_text else 0.0
            except ValueError as error:
                raise ValueError(
                    f"Invalid PDB atom values at {path}:{line_number}"
                ) from error
            if not all(math.isfinite(value) for value in coordinates + (occupancy,)):
                raise ValueError(
                    f"Non-finite PDB atom values at {path}:{line_number}"
                )

            element_field = line[76:78].strip() if len(line) >= 78 else ""
            element = (
                normalize_element(element_field)
                if element_field
                else infer_pdb_element(line[12:16])
            )
            atoms.append(
                PDBAtom(
                    coordinates=coordinates,
                    element=element,
                    occupancy=occupancy,
                    alternate_location=line[16:17].strip(),
                    residue_key=(
                        line[21:22],
                        line[22:26],
                        line[26:27],
                        line[17:20],
                    ),
                    atom_name=line[12:16].strip(),
                )
            )

    selected = select_primary_altlocs(atoms)
    selected = [atom for atom in selected if atom.element in allowed_elements]
    return atom_records_to_arrays(selected)


def select_primary_altlocs(atoms: Sequence[PDBAtom]) -> List[PDBAtom]:
    """Select one coordinate per residue atom while resolving alternate locations.

    Blank altLoc records are shared primary coordinates. If none exist for an
    atom, altLoc ``A`` is preferred. If neither blank nor ``A`` exists, the
    record with the highest occupancy is retained; ties use file order.

    Args:
        atoms: PDB atom records in file order.

    Returns:
        The selected atom records in their original file order.
    """
    groups = {}
    for atom in atoms:
        key = (atom.residue_key, atom.atom_name)
        groups.setdefault(key, []).append(atom)

    selected = []
    for alternatives in groups.values():
        blank = [atom for atom in alternatives if not atom.alternate_location]
        primary = [atom for atom in alternatives if atom.alternate_location == "A"]
        if blank:
            selected.append(blank[0])
        elif primary:
            selected.append(primary[0])
        else:
            selected.append(max(alternatives, key=lambda atom: atom.occupancy))

    selected_set = {id(atom) for atom in selected}
    return [atom for atom in atoms if id(atom) in selected_set]


def atom_records_to_arrays(
    atoms: Sequence[PDBAtom],
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert selected PDB records to coordinate and element arrays.

    Args:
        atoms: PDB records to convert.

    Returns:
        Coordinates with shape ``(N, 3)`` and normalized element symbols.
    """
    coordinates = np.asarray(
        [atom.coordinates for atom in atoms], dtype=np.float32
    ).reshape((-1, 3))
    elements = np.asarray([atom.element for atom in atoms], dtype="U2")
    return coordinates, elements


def mol2_atom_element(atom_type: str) -> str:
    """Map a MOL2 SYBYL atom type to an explicit element symbol.

    Args:
        atom_type: The complete SYBYL atom type token.

    Returns:
        The normalized element symbol, or the ``Du``/``LP`` marker for known
        non-element dummy and lone-pair records.

    Raises:
        ValueError: If ``atom_type`` is not a recognized SYBYL type or element.
    """
    if atom_type in MOL2_TYPE_TO_ELEMENT:
        return MOL2_TYPE_TO_ELEMENT[atom_type]

    normalized = normalize_element(atom_type)
    if normalized in PERIODIC_TABLE_SYMBOLS:
        return normalized
    raise ValueError(f"Unrecognized MOL2 atom type: {atom_type!r}")


def parse_mol2(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse ligand heavy atoms from a Tripos MOL2 file.

    Args:
        path: MOL2 file to parse.

    Returns:
        A pair containing an ``(N, 3)`` float coordinate array and an ``(N,)``
        Unicode element array.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If an atom record or SYBYL atom type is invalid.
    """
    coordinates = []
    elements = []
    inside_atoms = False

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.startswith("@<TRIPOS>ATOM"):
                inside_atoms = True
                continue
            if line.startswith("@<TRIPOS>"):
                inside_atoms = False
                continue
            if not inside_atoms or not line.strip():
                continue

            fields = line.split()
            if len(fields) < 6:
                raise ValueError(
                    f"Malformed MOL2 atom record at {path}:{line_number}"
                )
            try:
                atom_coordinates = tuple(float(value) for value in fields[2:5])
                element = mol2_atom_element(fields[5])
            except ValueError as error:
                raise ValueError(
                    f"Invalid MOL2 atom record at {path}:{line_number}: {error}"
                ) from error
            if not all(math.isfinite(value) for value in atom_coordinates):
                raise ValueError(
                    f"Non-finite MOL2 coordinates at {path}:{line_number}"
                )
            if element in LIGAND_ELEMENT_SET:
                coordinates.append(atom_coordinates)
                elements.append(element)

    return (
        np.asarray(coordinates, dtype=np.float32).reshape((-1, 3)),
        np.asarray(elements, dtype="U2"),
    )


def parse_sdf(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse ligand heavy atoms from a V2000 or V3000 SDF file.

    Element symbols are read directly from the SDF atom records; hydrogens and
    elements outside the ligand heavy-atom set are excluded.

    Args:
        path: SDF file to parse.

    Returns:
        A pair containing an ``(N, 3)`` float coordinate array and an ``(N,)``
        Unicode element array.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the SDF atom count or atom records are invalid.
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 4:
        raise ValueError(f"SDF is missing a counts line: {path}")

    coordinates = []
    elements = []
    counts_line = lines[3]
    if "V3000" in counts_line:
        inside_atoms = False
        for line_number, line in enumerate(lines, start=1):
            if "M  V30 BEGIN ATOM" in line:
                inside_atoms = True
                continue
            if "M  V30 END ATOM" in line:
                break
            if not inside_atoms:
                continue

            fields = line.split()
            try:
                element = normalize_element(fields[3])
                atom_coordinates = tuple(float(value) for value in fields[4:7])
            except (IndexError, ValueError) as error:
                raise ValueError(
                    f"Invalid V3000 atom record at {path}:{line_number}"
                ) from error
            append_sdf_atom(
                coordinates, elements, element, atom_coordinates, path, line_number
            )
    else:
        try:
            atom_count = int(counts_line[0:3])
        except ValueError as error:
            raise ValueError(f"Invalid SDF counts line in {path}") from error
        if atom_count < 0 or len(lines) < 4 + atom_count:
            raise ValueError(f"Incomplete SDF atom block in {path}")

        for atom_index, line in enumerate(lines[4 : 4 + atom_count], start=5):
            try:
                atom_coordinates = tuple(
                    float(line[start : start + 10]) for start in (0, 10, 20)
                )
                element = normalize_element(line[31:34])
            except ValueError as error:
                raise ValueError(
                    f"Invalid V2000 atom record at {path}:{atom_index}"
                ) from error
            append_sdf_atom(
                coordinates, elements, element, atom_coordinates, path, atom_index
            )

    return (
        np.asarray(coordinates, dtype=np.float32).reshape((-1, 3)),
        np.asarray(elements, dtype="U2"),
    )


def append_sdf_atom(
    coordinates: List[Tuple[float, float, float]],
    elements: List[str],
    element: str,
    atom_coordinates: Tuple[float, ...],
    path: Path,
    line_number: int,
) -> None:
    """Validate and retain one SDF atom if it is a supported ligand heavy atom.

    Args:
        coordinates: Coordinate list being built for the SDF.
        elements: Element list being built for the SDF.
        element: Normalized element symbol from the SDF record.
        atom_coordinates: Parsed Cartesian coordinates.
        path: SDF source path, used in validation errors.
        line_number: Source line number, used in validation errors.

    Raises:
        ValueError: If the atom does not have three finite coordinates.
    """
    if len(atom_coordinates) != 3 or not all(
        math.isfinite(value) for value in atom_coordinates
    ):
        raise ValueError(
            f"Invalid SDF coordinates at {path}:{line_number}"
        )
    if element in LIGAND_ELEMENT_SET:
        coordinates.append(atom_coordinates)
        elements.append(element)


def parse_ligand(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse ligand atoms according to the selected file's suffix.

    Args:
        path: MOL2, SDF, or PDB ligand file.

    Returns:
        A pair containing ligand heavy-atom coordinates and element symbols.

    Raises:
        OSError: If the ligand file cannot be read.
        ValueError: If the file has an unsupported suffix or invalid records.
    """
    suffix = path.suffix.lower()
    if suffix == ".mol2":
        return parse_mol2(path)
    if suffix == ".sdf":
        return parse_sdf(path)
    if suffix == ".pdb":
        return parse_pdb_atoms(
            path, record_types=("ATOM", "HETATM"), allowed_elements=LIGAND_ELEMENT_SET
        )
    raise ValueError(f"Unsupported ligand file type: {path}")


def find_ligand_file(complex_dir: Path, pdb_id: str) -> Path:
    """Select the preferred available ligand file for a complex.

    MOL2 is preferred because it carries explicit SYBYL atom types, followed by
    SDF and then PDB. A selected but malformed file is reported as a parse
    failure; the parser does not silently fall back to another format.

    Args:
        complex_dir: Directory containing one refined complex.
        pdb_id: Four-character PDB identifier.

    Returns:
        The first available ligand path in the documented preference order.

    Raises:
        FileNotFoundError: If no supported ligand file is present.
    """
    for suffix in (".mol2", ".sdf", ".pdb"):
        path = complex_dir / f"{pdb_id}_ligand{suffix}"
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No MOL2, SDF, or PDB ligand file found for {pdb_id} in {complex_dir}"
    )


def minimum_interatomic_distance(
    protein_coordinates: np.ndarray, ligand_coordinates: np.ndarray
) -> Optional[float]:
    """Compute the minimum distance between any two parsed heavy atoms.

    The calculation includes protein-protein, ligand-ligand, and protein-ligand
    pairs, so unusually close coordinates from any source are reported.

    Args:
        protein_coordinates: Protein coordinates with shape ``(N, 3)``.
        ligand_coordinates: Ligand coordinates with shape ``(M, 3)``.

    Returns:
        The shortest pair distance in Angstroms, or ``None`` when fewer than
        two atoms are available.
    """
    coordinates = np.concatenate(
        (protein_coordinates, ligand_coordinates), axis=0
    )
    if len(coordinates) < 2:
        return None
    nearest_distances, _ = cKDTree(coordinates).query(coordinates, k=2)
    return float(np.min(nearest_distances[:, 1]))


def protein_center_of_mass(
    coordinates: np.ndarray, elements: np.ndarray
) -> Optional[np.ndarray]:
    """Calculate the heavy-atom, element-mass-weighted protein center of mass.

    Args:
        coordinates: Protein coordinates with shape ``(N, 3)``.
        elements: Protein element symbols corresponding to each coordinate.

    Returns:
        A three-element COM array, or ``None`` if the protein has no retained
        heavy atoms.
    """
    if len(coordinates) == 0:
        return None
    masses = np.asarray([ATOMIC_MASSES[element] for element in elements])
    return np.average(coordinates, axis=0, weights=masses)


def build_quality_report(
    pdb_id: str,
    protein_coordinates: np.ndarray,
    protein_elements: np.ndarray,
    ligand_coordinates: np.ndarray,
    ligand_elements: np.ndarray,
) -> Dict[str, object]:
    """Measure atom-class coverage and geometry sanity checks for a complex.

    A ligand centroid more than 75 Angstroms from the full-protein COM is
    flagged, matching the maximum intended spatial cutoff.

    Args:
        pdb_id: Four-character PDB identifier.
        protein_coordinates: Retained protein heavy-atom coordinates.
        protein_elements: Element symbols corresponding to protein coordinates.
        ligand_coordinates: Retained ligand heavy-atom coordinates.
        ligand_elements: Element symbols corresponding to ligand coordinates.

    Returns:
        A quality-report row containing atom-class counts, geometric metrics,
        status, and human-readable issue names.
    """
    protein_counts = {
        element: int(np.count_nonzero(protein_elements == element))
        for element in PROTEIN_ELEMENTS
    }
    ligand_counts = {
        element: int(np.count_nonzero(ligand_elements == element))
        for element in LIGAND_ELEMENTS
    }
    issues = [
        f"zero_protein_{element}_atoms"
        for element, count in protein_counts.items()
        if count == 0
    ]
    issues.extend(
        f"zero_ligand_{element}_atoms"
        for element, count in ligand_counts.items()
        if count == 0
    )

    min_distance = minimum_interatomic_distance(
        protein_coordinates, ligand_coordinates
    )
    if (
        min_distance is not None
        and min_distance < MIN_INTERATOMIC_DISTANCE_ANGSTROM
    ):
        issues.append("min_interatomic_distance_below_0.8_angstrom")

    protein_com = protein_center_of_mass(protein_coordinates, protein_elements)
    if len(ligand_coordinates) and protein_com is not None:
        ligand_centroid = np.mean(ligand_coordinates, axis=0)
        centroid_com_distance = float(np.linalg.norm(ligand_centroid - protein_com))
        if centroid_com_distance > MAX_LIGAND_CENTROID_TO_PROTEIN_COM_ANGSTROM:
            issues.append("ligand_centroid_to_protein_com_over_75_angstrom")
    else:
        centroid_com_distance = None
        issues.append("ligand_centroid_to_protein_com_unavailable")

    report = {
        "pdb_id": pdb_id,
        "status": "warning" if issues else "ok",
        "protein_atom_count": len(protein_coordinates),
        "ligand_atom_count": len(ligand_coordinates),
        "min_interatomic_distance_angstrom": min_distance,
        "ligand_centroid_to_protein_com_angstrom": centroid_com_distance,
        "issues": " | ".join(issues),
        "parse_error": "",
    }
    report.update(
        {f"protein_{element}_atoms": count for element, count in protein_counts.items()}
    )
    report.update(
        {f"ligand_{element}_atoms": count for element, count in ligand_counts.items()}
    )
    return report


def cache_complex(
    pdb_id: str,
    protein_coordinates: np.ndarray,
    protein_elements: np.ndarray,
    ligand_coordinates: np.ndarray,
    ligand_elements: np.ndarray,
    cache_dir: Path,
) -> Path:
    """Write parsed coordinates and element arrays to a compressed NPZ cache.

    The archive contains ``pdb_id``, ``protein_coordinates``,
    ``protein_elements``, ``ligand_coordinates``, and ``ligand_elements``.
    Coordinate arrays are stored as float32; element arrays are Unicode.

    Args:
        pdb_id: Four-character PDB identifier.
        protein_coordinates: Retained protein heavy-atom coordinates.
        protein_elements: Element symbols corresponding to protein coordinates.
        ligand_coordinates: Retained ligand heavy-atom coordinates.
        ligand_elements: Element symbols corresponding to ligand coordinates.
        cache_dir: Directory where the per-complex archive is written.

    Returns:
        The path to the newly written NPZ archive.

    Raises:
        OSError: If the cache cannot be written.
    """
    cache_path = cache_dir / f"{pdb_id}.npz"
    np.savez_compressed(
        cache_path,
        pdb_id=np.asarray(pdb_id),
        protein_coordinates=protein_coordinates,
        protein_elements=protein_elements,
        ligand_coordinates=ligand_coordinates,
        ligand_elements=ligand_elements,
    )
    return cache_path


def parse_and_cache_complex(complex_dir: Path, cache_dir: Path) -> Dict[str, object]:
    """Parse and cache one refined complex using its full protein structure.

    Args:
        complex_dir: Directory for a single refined complex.
        cache_dir: Destination for the compressed coordinate archive.

    Returns:
        A quality-report row for the parsed complex.

    Raises:
        FileNotFoundError: If the full protein or ligand file is missing.
        OSError: If an input cannot be read or the cache cannot be written.
        ValueError: If the PDB, ligand, or PDB identifier is invalid.
    """
    pdb_id = complex_dir.name.lower()
    if not PDB_ID_PATTERN.fullmatch(pdb_id):
        raise ValueError(f"Invalid refined complex directory name: {complex_dir}")

    protein_path = complex_dir / f"{pdb_id}_protein.pdb"
    ligand_path = find_ligand_file(complex_dir, pdb_id)
    protein_coordinates, protein_elements = parse_pdb_atoms(
        protein_path, record_types=("ATOM",), allowed_elements=PROTEIN_ELEMENT_SET
    )
    ligand_coordinates, ligand_elements = parse_ligand(ligand_path)

    report = build_quality_report(
        pdb_id,
        protein_coordinates,
        protein_elements,
        ligand_coordinates,
        ligand_elements,
    )
    cache_complex(
        pdb_id,
        protein_coordinates,
        protein_elements,
        ligand_coordinates,
        ligand_elements,
        cache_dir,
    )
    return report


def write_quality_report(rows: Sequence[Dict[str, object]], path: Path) -> None:
    """Write one quality row per refined complex to a CSV report.

    Args:
        rows: Quality measurements and parse-failure rows.
        path: Destination CSV path.

    Raises:
        OSError: If the report cannot be written.
    """
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Parse every refined complex, cache structures, and report quality issues.

    Parse failures are recorded in the quality report while processing
    continues for the remaining complexes. A nonzero failure summary is raised
    after the report has been written.

    Raises:
        FileNotFoundError: If the refined directory is missing.
        RuntimeError: If the number of complex directories is not 1,300 or any
            complex could not be parsed and cached.
        OSError: If cache or report output cannot be written.
    """
    if not REFINED_DIR.is_dir():
        raise FileNotFoundError(f"Refined directory not found: {REFINED_DIR}")

    complex_dirs = sorted(path for path in REFINED_DIR.iterdir() if path.is_dir())
    if len(complex_dirs) != EXPECTED_COMPLEX_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_COMPLEX_COUNT} refined complexes, "
            f"found {len(complex_dirs)} in {REFINED_DIR}"
        )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    report_rows = []
    failures = []
    for complex_dir in complex_dirs:
        pdb_id = complex_dir.name.lower()
        try:
            report_rows.append(parse_and_cache_complex(complex_dir, CACHE_DIR))
        except (OSError, ValueError) as error:
            failures.append((pdb_id, str(error)))
            report_rows.append(
                {
                    "pdb_id": pdb_id,
                    "status": "parse_error",
                    "protein_atom_count": "",
                    "ligand_atom_count": "",
                    "min_interatomic_distance_angstrom": "",
                    "ligand_centroid_to_protein_com_angstrom": "",
                    "issues": "parse_error",
                    "parse_error": str(error),
                }
            )

    write_quality_report(report_rows, QUALITY_REPORT_PATH)
    if failures:
        preview = "; ".join(
            f"{pdb_id}: {message}" for pdb_id, message in failures[:10]
        )
        raise RuntimeError(
            f"Failed to parse/cache {len(failures)} of {len(complex_dirs)} "
            f"complexes. See {QUALITY_REPORT_PATH}. First failures: {preview}"
        )


if __name__ == "__main__":
    main()