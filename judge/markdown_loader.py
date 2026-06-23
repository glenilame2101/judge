from pathlib import Path
from typing import Literal
import yaml

OutputName = Literal["gpt", "qwen", "lightrag"]
SectionName = Literal["class", "file", "process"]

KEY_MAP = {
    "gpt": "GPT_Output",
    "qwen": "Qwen_Output",
    "lightrag": "Output_With_LightRAG",
}

VALID_SECTIONS = {"class", "file", "process"}


def load_config_paths(config_path: str | Path = "paths.yaml") -> dict[str, Path]:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as file_handle:
        raw_paths = yaml.safe_load(file_handle)

    return {key: Path(value) for key, value in raw_paths.items()}


def resolve_main_folder(
    main_folder_name: str,
    config_path: str | Path = "paths.yaml",
) -> Path:
    paths = load_config_paths(config_path)
    normalized_name = main_folder_name.strip().lower()

    yaml_key = KEY_MAP.get(normalized_name)
    if yaml_key is None:
        key_lookup = {key.lower(): key for key in paths}
        matched_key = key_lookup.get(normalized_name)
        if matched_key is None:
            valid_names = sorted(list(KEY_MAP) + list(paths))
            raise KeyError(
                "Unknown main folder name "
                f"'{main_folder_name}'. Valid names: {valid_names}"
            )
        yaml_key = matched_key

    folder = paths[yaml_key]
    if not folder.exists():
        raise FileNotFoundError(f"Configured folder not found: {folder}")

    return folder


def get_markdown_folder(
    main_folder_name: str | None = None,
    section: SectionName = "class",
    config_path: str | Path = "paths.yaml",
) -> Path:
    if section not in VALID_SECTIONS:
        raise ValueError(f"section must be one of {sorted(VALID_SECTIONS)}")

    if main_folder_name is None:
        main_folder_name = input(
            "Enter main folder name (gpt, qwen, lightrag or YAML key): "
        ).strip()

    if not main_folder_name:
        raise ValueError("main_folder_name is required")

    base_folder = resolve_main_folder(main_folder_name, config_path)
    section_folder = base_folder / section
    if not section_folder.exists():
        raise FileNotFoundError(f"Folder not found: {section_folder}")

    return section_folder


def get_markdown_paths(
    main_folder_name: str | None = None,
    section: SectionName = "class",
    config_path: str | Path = "paths.yaml",
    recursive: bool = True,
) -> list[Path]:
    folder = get_markdown_folder(main_folder_name, section, config_path)
    pattern = "**/*.md" if recursive else "*.md"
    return sorted(folder.glob(pattern))


def load_markdown_contents(markdown_paths: list[Path]) -> dict[str, str]:
    return {path.name: path.read_text(encoding="utf-8") for path in markdown_paths}


def list_markdown_paths(
    output_name: OutputName,
    section: SectionName = "class",
    config_path: str | Path = "paths.yaml",
    recursive: bool = True,
    as_text: bool = False,
) -> list[Path] | dict[str, str]:
    files = get_markdown_paths(output_name, section, config_path, recursive)

    if as_text:
        return load_markdown_contents(files)
    return files


def list_markdown_files(
    output_name: OutputName,
    section: SectionName = "class",
    config_path: str | Path = "paths.yaml",
    recursive: bool = True,
    as_text: bool = False,
) -> list[Path] | dict[str, str]:
    return list_markdown_paths(output_name, section, config_path, recursive, as_text)
