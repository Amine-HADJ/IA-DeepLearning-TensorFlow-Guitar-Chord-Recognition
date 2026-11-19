"""Dataset acquisition, verified extraction, and official metadata."""

from pathlib import Path
import json
import zipfile
from urllib.request import urlopen


def download_and_verify(DATA_DIR):
    """Download/check official archives once and reject unsafe extraction paths."""
    import tensorflow as tf

    dataset_dir = DATA_DIR / "guitarset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://zenodo.org/records/3371780/files"
    files = [
        {
            "name": "audio_mono-mic.zip",
            "folder": "audio_mono-mic",
            "md5": "275966d6610ac34999b58426beb119c3",
        },
        {
            "name": "audio_mono-pickup_mix.zip",
            "folder": "audio_mono-pickup_mix",
            "md5": "aecce79f425a44e2055e46f680e10f6a",
        },
        {
            "name": "annotation.zip",
            "folder": "annotations",
            "md5": "b39b78e63d3446f2e54ddb7a54df9b10",
        },
    ]
    print("Dataset directory:", dataset_dir)
    for file_info in files:
        name = file_info["name"]
        download_url = f"{base_url}/{name}?download=1"
        print(f"\nPreparing {name}")
        archive_path = Path(
            tf.keras.utils.get_file(
                fname=name,
                origin=download_url,
                cache_dir=str(dataset_dir),
                cache_subdir="archives",
                file_hash=file_info["md5"],
                hash_algorithm="md5",
                extract=False,
            )
        )
        output_dir = dataset_dir / file_info["folder"]
        extraction_marker = output_dir / ".extraction_complete"
        if extraction_marker.exists():
            print("Already extracted:", output_dir)
            continue
        output_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path, "r") as archive:
            extraction_root = output_dir.resolve()
            for member in archive.infolist():
                destination = (extraction_root / member.filename).resolve()
                if not destination.is_relative_to(extraction_root):
                    raise ValueError(f"Unsafe archive path: {member.filename}")
            archive.extractall(output_dir)
        extraction_marker.touch()
        print("Extraction completed:", output_dir)
    microphone_files = sorted((dataset_dir / "audio_mono-mic").rglob("*.wav"))
    pickup_files = sorted((dataset_dir / "audio_mono-pickup_mix").rglob("*.wav"))
    annotation_files = sorted((dataset_dir / "annotations").rglob("*.jams"))
    print("Microphone recordings:", len(microphone_files))
    print("Pickup recordings:    ", len(pickup_files))
    print("Annotation files:     ", len(annotation_files))
    if not microphone_files or not pickup_files or not annotation_files:
        raise ValueError(
            "Dataset extraction is missing microphone, pickup, or annotation files."
        )
    print("\nExample audio file:", microphone_files[0].name)
    print("Example annotation:", annotation_files[0].name)
    return (dataset_dir, microphone_files, pickup_files, annotation_files)


def inspect_metadata(dataset_dir):
    """Read and display the cached official Zenodo metadata."""
    metadata_url = "https://zenodo.org/api/records/3371780"
    cache_path = dataset_dir / "zenodo_metadata.json"
    if cache_path.exists():
        zenodo_record = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        with urlopen(metadata_url, timeout=30) as response:
            zenodo_record = json.load(response)
        cache_path.write_text(json.dumps(zenodo_record, indent=2), encoding="utf-8")
    metadata = zenodo_record["metadata"]
    print("Dataset:", metadata["title"])
    print("Version:", metadata.get("version", "Not specified"))
    print("DOI:", metadata.get("doi", "Not specified"))
    print("Source: https://zenodo.org/records/3371780")
    print("License:", metadata.get("license", "Not specified"))
    print("\nAnnotation format: JAMS, a JSON-based format")
    print("Selected captures: mono microphone and mono pickup mix")
    print("Download method: TensorFlow get_file with MD5 verification")
    return metadata
