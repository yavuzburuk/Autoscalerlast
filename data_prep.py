import argparse
import shutil
import zipfile
from pathlib import Path


VALID_PRESETS = [
    "BeautifulHugeHall01",
    "BeautifulVintageHall",
    "Car",
    "ColoredRoomA",
    "ConcertHallLA",
    "DrumSlap",
    "MediumChamber",
    "ModulatedMidDomination",
    "NotchedGateforDrums",
    "VocalReflectionsBright",
]

VALID_GENRES = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
]


def ensure_drive_connection(drive_mount_path=Path("/content/drive")):
    my_drive_path = drive_mount_path / "MyDrive"
    if my_drive_path.exists():
        return True

    try:
        from google.colab import drive
    except ImportError:
        print(
            "Error: Google Drive is not connected and google.colab is unavailable. "
            "Run this script in Colab or mount Drive manually."
        )
        return False

    try:
        drive.mount(str(drive_mount_path), force_remount=False)
    except Exception as exc:
        print(f"Error: Failed to connect Google Drive: {exc}")
        return False

    if my_drive_path.exists():
        print(f"Connected Google Drive at '{drive_mount_path}'.")
        return True

    print(f"Error: Google Drive mount completed but '{my_drive_path}' was not found.")
    return False


def count_files(directory_path):
    folder = Path(directory_path)

    if not folder.is_dir():
        print(f"Error: The path '{directory_path}' is not a valid directory.")
        return

    files = [file_path for file_path in folder.iterdir() if file_path.is_file()]
    print(f"Total files in '{folder.absolute()}': {len(files)}")


def prep_data(genres, presets):
    content_dir = Path("/content/")
    drive_base = Path("/content/drive/MyDrive/data/atmos_4")

    if not ensure_drive_connection():
        return

    if not drive_base.exists():
        print(f"Error: Expected data directory was not found: '{drive_base}'")
        return

    dirs = {
        "mel_zip": content_dir / "mel_input_zip",
        "wav_zip": content_dir / "wav_input_zip",
        "mel_ext": content_dir / "mels",
        "wav_ext": content_dir / "wavs",
    }
    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)

    for genre in genres:
        for preset in presets:
            sources = {
                "mel": drive_base / f"npy/{genre}/{genre}_{preset}.zip",
                "wav": drive_base / f"wav/{genre}/{genre}_{preset}.zip",
            }

            for key, src in sources.items():
                if src.exists():
                    zip_dest = dirs[f"{key}_zip"] / src.name
                    shutil.copy(src, zip_dest)

                    extract_to = dirs[f"{key}_ext"]
                    with zipfile.ZipFile(zip_dest, "r") as zip_ref:
                        zip_ref.extractall(extract_to)

                    print(
                        f"Processed: {genre}_{preset} ({key}) -> Unzipped to {extract_to.name}"
                    )
                else:
                    print(f"Missing: {src.name} on Drive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process folders and genres.")
    parser.add_argument("--path", type=str, help="The path to the folder to scan")
    parser.add_argument(
        "--genres",
        nargs="+",
        default=VALID_GENRES,
        choices=VALID_GENRES,
        help="List of genres separated by spaces (for example: jazz rock pop)",
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        default=["ConcertHallLA", "ModulatedMidDomination"],
        choices=VALID_PRESETS,
        help="List of presets separated by spaces",
    )

    try:
        args = parser.parse_args()

        print(f"\nStarting data prep for: Genres: {args.genres} - Presets: {args.presets}")
        prep_data(args.genres, args.presets)
        print("\nProcess finished.")
    except SystemExit:
        pass
