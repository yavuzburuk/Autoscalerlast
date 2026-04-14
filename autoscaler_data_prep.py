
import argparse
import shutil
import zipfile
from pathlib import Path
import os


VALID_PRESETS = [
    'BeautifulHugeHall01', 'BeautifulVintageHall', 'Car', 'ColoredRoomA', 
    'ConcertHallLA', 'DrumSlap', 'MediumChamber', 'ModulatedMidDomination', 
    'NotchedGateforDrums', 'VocalReflectionsBright'
]

VALID_GENRES = [
    "blues", "classical", "country", "disco", "hiphop", 
    "jazz", "metal", "pop", "reggae", "rock"
]

def count_files(directory_path):
    # Convert string input to a Path object
    folder = Path(directory_path)

    if not folder.is_dir():
        print(f"Error: The path '{directory_path}' is not a valid directory.")
        return

    # Using a list comprehension to count items that are files (not folders)
    # Use folder.rglob('*') if you want to count files in subdirectories too!
    files = [f for f in folder.iterdir() if f.is_file()]
    
    print(f"Total files in '{folder.absolute()}': {len(files)}")


def prep_data(genres, presets): 
    content_dir = Path("/content/")
    drive_base_atmos = Path("/content/drive/MyDrive/data/atmos_4/npy/")
    drive_base_stereo = Path("/content/drive/MyDrive/data/stereo_0/")
    
    if not drive_base_atmos.exists():
        print("❌ Error: Google Drive path not found. Is it mounted?")
        return
    if not drive_base_stereo.exists():
        print("❌ Error: Google Drive path not found. Is it mounted?")
        return

    # Create directories: the 'zip' storage and the 'extracted' folders
    dirs = {
        "mels_input_zip": content_dir / "mels_input_zip",
        "mels_output_zip": content_dir / "mels_output_zip",
        "mels_input_ext": content_dir / "mels_input",
        "mels_output_ext": content_dir / "mels_output"
    }

    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)

    for genre in genres:
        for preset in presets:
            sources = {
                "mels_input": drive_base_stereo / f"{genre}/{genre}_{preset}.zip",
                "mels_output": drive_base_atmos / f"{genre}/{genre}_{preset}.zip",

            }

            for key, src in sources.items():
                if src.exists():
                    # 1. Copy the zip file
                    zip_dest = dirs[f"{key}_zip"] / src.name
                    shutil.copy(src, zip_dest)
                    
                    # 2. Unzip to the target folder (mels or wavs)
                    extract_to = dirs[f"{key}_ext"]
                    with zipfile.ZipFile(zip_dest, 'r') as zip_ref:
                        zip_ref.extractall(extract_to)
                    
                    print(f"✅ Processed: {genre}_{preset} ({key}) -> Unzipped to {extract_to.name}")
                else:
                    print(f"❓ Missing: {src.name} on Drive")   

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process folders and genres.")
    
    # Add all arguments to the same parser
    parser.add_argument("--path", type=str, help="The path to the folder to scan")
    parser.add_argument("--genres", nargs="+", default=VALID_GENRES, choices=VALID_GENRES, help="List of genres separated by spaces (e.g., jazz rock pop)")
    parser.add_argument("--presets", nargs="+", default=["ConcertHallLA" , "ModulatedMidDomination"], choices=VALID_PRESETS, help="List of presets seğerated by space")

    
    try:
        args = parser.parse_args()
        
        print(f"\n🚀 Starting data prep for: Genres: {args.genres} - Presets: {args.presets} ")
        prep_data(args.genres, args.presets)
        print("\n✨ Process finished.")
        
    except SystemExit:
        # This catches the argparse "invalid choice" error to keep the output clean
        pass

    os.chdir("/content/mels_input")
    file_list = os.listdir()
    print(len(file_list))

    os.chdir("/content/mels_output")
    file_list = os.listdir()
    print(len(file_list))    








