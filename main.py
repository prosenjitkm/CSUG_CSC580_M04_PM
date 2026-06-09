"""Standalone face matching app for the assignment.

This program asks for:
1. A reference picture containing exactly one face.
2. A group picture containing one or more faces.

It then reports whether the reference person appears in the group picture.

Run:
    python main.py

Optional command-line use:
    python main.py --person path\\to\\person.jpg --group path\\to\\group.jpg
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import types
from importlib import resources
from pathlib import Path


def install_pkg_resources_shim() -> None:
    """Provide the one pkg_resources function used by face_recognition_models.

    Some newer Python environments do not include setuptools/pkg_resources by
    default. Keeping this small shim inside main.py makes the submission work
    without needing the separate pkg_resources.py helper file.
    """
    if importlib.util.find_spec("pkg_resources") is not None:
        return

    pkg_resources = types.ModuleType("pkg_resources")

    def resource_filename(package_or_requirement: str, resource_name: str) -> str:
        return str(resources.files(package_or_requirement).joinpath(resource_name))

    pkg_resources.resource_filename = resource_filename
    sys.modules["pkg_resources"] = pkg_resources


install_pkg_resources_shim()


def run_pip_install(command: list[str]) -> None:
    """Run a pip install command with the current Python executable."""
    print("\nInstalling missing dependency packages...")
    print("Running:", " ".join(command))
    subprocess.check_call(command)


def install_missing_dependencies() -> None:
    """Install packages needed by face_recognition if they are missing."""
    try:
        import face_recognition  # noqa: F401
        return
    except ImportError:
        pass

    python = sys.executable
    try:
        run_pip_install(
            [
                python,
                "-m",
                "pip",
                "install",
                "dlib-bin",
                "face_recognition_models",
                "Click",
                "numpy",
                "Pillow",
            ]
        )
        run_pip_install(
            [
                python,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "face_recognition",
            ]
        )
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "\nAutomatic dependency installation failed.\n"
            "Please make sure Python and pip are installed correctly, then try again.\n"
            f"Failed command exit code: {exc.returncode}"
        ) from exc


install_missing_dependencies()

try:
    import face_recognition
except ImportError as exc:
    raise SystemExit(
        "\nThe required face_recognition package is still missing after installation.\n"
        "Try running this file again, or install the packages manually with:\n"
        "    python -m pip install dlib-bin face_recognition_models Click numpy Pillow\n"
        "    python -m pip install --no-deps face_recognition"
    ) from exc


DEFAULT_TOLERANCE = 0.6


def choose_image_with_dialog(title: str) -> Path | None:
    """Open a file picker and return the selected image path, if possible."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title=title,
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return Path(file_path) if file_path else None


def ask_for_image_path(prompt: str, dialog_title: str) -> Path:
    """Ask the user for an image path, using a file dialog when available."""
    print(f"\n{prompt}")
    selected_path = choose_image_with_dialog(dialog_title)
    if selected_path:
        print(f"Selected: {selected_path}")
        return selected_path

    while True:
        typed_path = input("Enter the image file path: ").strip().strip('"')
        path = Path(typed_path)
        if path.is_file():
            return path
        print(f"File not found: {path}")


def load_image(image_path: str | Path):
    """Load an image file with face_recognition."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    return face_recognition.load_image_file(str(path))


def get_single_face_encoding(image_path: str | Path):
    """Return the only face encoding in the reference image."""
    image = load_image(image_path)
    encodings = face_recognition.face_encodings(image)

    if not encodings:
        raise ValueError(f"No face was detected in the reference image: {image_path}")
    if len(encodings) > 1:
        raise ValueError(
            "The reference image must contain exactly one face, but "
            f"{len(encodings)} faces were detected: {image_path}"
        )

    return encodings[0]


def get_group_face_encodings(image_path: str | Path):
    """Return all face encodings found in the group image."""
    image = load_image(image_path)
    encodings = face_recognition.face_encodings(image)

    if not encodings:
        raise ValueError(f"No faces were detected in the group image: {image_path}")

    return encodings


def compare_person_to_group(
    person_image: str | Path,
    group_image: str | Path,
    tolerance: float = DEFAULT_TOLERANCE,
):
    """Compare one reference face against every face in a group image."""
    person_encoding = get_single_face_encoding(person_image)
    group_encodings = get_group_face_encodings(group_image)

    distances = face_recognition.face_distance(group_encodings, person_encoding)
    matches = face_recognition.compare_faces(
        group_encodings,
        person_encoding,
        tolerance=tolerance,
    )
    best_index = int(distances.argmin())
    return matches, distances, best_index


def print_results(matches, distances, best_index: int) -> None:
    """Print a readable comparison report."""
    print("\nFace comparison results:")
    for index, (is_match, distance) in enumerate(zip(matches, distances), start=1):
        status = "MATCH" if is_match else "NO MATCH"
        print(f"  Face {index}: {status} (distance={distance:.4f})")

    if any(matches):
        print(
            "\nResult: the person appears in the group photo "
            f"(best match: face {best_index + 1})."
        )
    else:
        print("\nResult: the person does not appear in the group photo.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check whether a person appears in a group photo."
    )
    parser.add_argument(
        "--person",
        help="Path to the single-face reference image. If omitted, the app asks for it.",
    )
    parser.add_argument(
        "--group",
        help="Path to the group photo. If omitted, the app asks for it.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help="Lower values are stricter. Default: 0.6",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    person_image = args.person or ask_for_image_path(
        "Choose the picture that contains exactly one face.",
        "Choose the single-face reference picture",
    )
    group_image = args.group or ask_for_image_path(
        "Choose the group picture that may contain the same person.",
        "Choose the group picture",
    )

    try:
        matches, distances, best_index = compare_person_to_group(
            person_image,
            group_image,
            tolerance=args.tolerance,
        )
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1

    print_results(matches, distances, best_index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
