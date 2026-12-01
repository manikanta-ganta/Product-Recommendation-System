from pathlib import Path
from urllib.parse import urlparse


def resolve_local_catalogue_image(image_url, project_root):
    if not image_url:
        return None

    relative_path = Path(str(image_url))
    expected_prefix = Path("assets") / "product_images"
    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or relative_path.parts[:2] != expected_prefix.parts
    ):
        return None

    root = Path(project_root).resolve()
    image_root = (root / expected_prefix).resolve()
    image_path = (root / relative_path).resolve()
    try:
        image_path.relative_to(image_root)
    except ValueError:
        return None

    return image_path if image_path.is_file() else None


def catalogue_image_source(image, project_root):
    if image.get("match_status") not in {"Exact Match", "Representative"}:
        return None

    image_url = str(image.get("image_url", "")).strip()
    if not image_url:
        return None

    local_image = resolve_local_catalogue_image(image_url, project_root)
    if local_image:
        return local_image

    parsed_url = urlparse(image_url)
    if parsed_url.scheme == "https" and parsed_url.netloc:
        return image_url

    return None
