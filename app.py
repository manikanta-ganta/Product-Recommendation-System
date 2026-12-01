from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

from catalogue_images import catalogue_image_source, resolve_local_catalogue_image
from recommendation_schema import add_model_discount_feature

try:
    from recommendation import recommend_products
except Exception as exc:
    recommend_products = None
    RECOMMENDATION_IMPORT_ERROR = exc
else:
    RECOMMENDATION_IMPORT_ERROR = None


st.set_page_config(
    page_title="Product Recommendation System",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ALIASES = {
    "customer_id": {"customerid", "customer_id", "customer", "userid", "user_id"},
    "age": {"age", "customerage", "customer_age"},
    "gender": {"gender", "customergender", "customer_gender"},
    "region": {"region", "customerregion", "customer_region"},
    "customer_segment": {"customersegment", "customer_segment", "segment"},
    "monthly_spend": {
        "monthlyspend",
        "monthly_spend",
        "monthlyexpenditure",
        "monthly_expenditure",
        "spend",
    },
    "product_id": {"productid", "product_id", "itemid", "item_id", "sku"},
    "category": {"category", "productcategory", "product_category"},
    "brand": {"brand", "productbrand", "product_brand"},
    "price": {"price", "productprice", "product_price"},
    "discount": {
        "discount",
        "discountpct",
        "discount_pct",
        "productdiscount",
        "product_discount",
        "productdiscountpct",
        "product_discount_pct",
    },
    "product_rating": {
        "productrating",
        "product_rating",
        "rating",
        "stars",
    },
    "image_url": {
        "imageurl",
        "image_url",
        "image",
        "productimage",
        "product_image",
    },
}

FALLBACK_IMAGE_URLS = {
    "Beauty": "https://thumb.wikimedia.org/wikipedia/commons/thumb/0/03/Korean_cosmetic_products.jpg/960px-Korean_cosmetic_products.jpg",
    "Books": "https://thumb.wikimedia.org/wikipedia/commons/thumb/3/32/Stack_of_Books_for_decor.jpg/960px-Stack_of_Books_for_decor.jpg",
    "Electronics": "https://thumb.wikimedia.org/wikipedia/commons/thumb/9/98/Lenovo_2026-08-07_products.jpg/960px-Lenovo_2026-08-07_products.jpg",
    "Fashion": "https://thumb.wikimedia.org/wikipedia/commons/thumb/8/89/On_Clouds_running_shoes.jpg/960px-On_Clouds_running_shoes.jpg",
    "Home & Kitchen": "https://thumb.wikimedia.org/wikipedia/commons/thumb/7/7d/Hitachi_pressure_rice_cookers.jpg/960px-Hitachi_pressure_rice_cookers.jpg",
    "Sports": "https://thumb.wikimedia.org/wikipedia/commons/thumb/8/8d/Mammothbasketball.JPG/960px-Mammothbasketball.JPG",
}

PRODUCTS_WITHOUT_FALLBACK_IMAGES = {
    "P200208",
    "P200318",
    "P200249",
    "P200549",
    "P200367",
}

SHOWCASE_CUSTOMER_IDS = ("C101778", "C102223")
CATALOGUE_CSV_NAMES = {
    "products_catalogue.csv",
    "products_catalogue_images.csv",
}


def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def canonicalize(frame):
    aliases = {
        normalize_name(alias): canonical
        for canonical, names in ALIASES.items()
        for alias in names
    }
    rename = {}

    for column in frame.columns:
        canonical = aliases.get(normalize_name(column))
        if canonical and canonical not in frame.columns:
            rename[column] = canonical

    return frame.rename(columns=rename)


@st.cache_data(show_spinner=False)
def load_csv_files():
    root = Path(__file__).resolve().parent
    folders = [
        root,
        root / "data",
        root / "data" / "raw",
        root / "datasets",
    ]

    files = []
    for folder in folders:
        if folder.is_dir():
            files.extend(folder.glob("*.csv"))

    frames = {}
    for path in dict.fromkeys(files):
        if path.name in CATALOGUE_CSV_NAMES:
            continue
        try:
            frames[path] = canonicalize(pd.read_csv(path))
        except Exception as exc:
            raise RuntimeError(f"Could not read {path.name}: {exc}") from exc

    return frames


@st.cache_data(show_spinner=False)
def load_real_catalogue():
    root = Path(__file__).resolve().parent
    catalogue_path = root / "products_catalogue.csv"
    images_path = root / "products_catalogue_images.csv"
    catalogue = pd.read_csv(catalogue_path, dtype=str, keep_default_na=False)
    images = pd.read_csv(images_path, dtype=str, keep_default_na=False)

    required_catalogue_columns = {
        "product_id",
        "product_name",
        "category",
        "subcategory",
        "brand",
    }
    required_image_columns = {
        "product_id",
        "product_name",
        "brand",
        "image_url",
        "match_status",
        "http_status",
        "content_type",
        "detected_image_type",
        "final_url",
        "source_page",
        "verification_note",
        "verification_date",
    }
    missing_catalogue = required_catalogue_columns - set(catalogue.columns)
    missing_images = required_image_columns - set(images.columns)
    if missing_catalogue or missing_images:
        raise ValueError(
            "Catalogue files are missing required columns: "
            f"products={sorted(missing_catalogue)}, "
            f"images={sorted(missing_images)}"
        )
    if catalogue["product_id"].duplicated().any():
        raise ValueError("products_catalogue.csv contains duplicate product IDs.")
    if images["product_id"].duplicated().any():
        raise ValueError(
            "products_catalogue_images.csv contains duplicate product IDs."
        )
    if set(catalogue["product_id"]) != set(images["product_id"]):
        raise ValueError(
            "Catalogue and image mapping must cover exactly the same product IDs."
        )

    images["product_id"] = images["product_id"].astype(str)
    catalogue["product_id"] = catalogue["product_id"].astype(str)
    image_lookup = images.set_index("product_id")
    for _, product in catalogue.iterrows():
        image = image_lookup.loc[product["product_id"]]
        if (
            image["product_name"] != product["product_name"]
            or image["brand"] != product["brand"]
        ):
            raise ValueError(
                "Image mapping metadata does not match catalogue product "
                f"{product['product_id']}."
            )
        if image["match_status"] not in {
            "Exact Match",
            "Representative",
            "Unverified",
            "Unavailable",
        }:
            raise ValueError(
                f"Invalid match status for {product['product_id']}."
            )
        if (
            image["match_status"] in {"Unverified", "Unavailable"}
            and image["image_url"]
        ):
            raise ValueError(
                "Unverified or unavailable image mappings must not have an image URL."
            )

    return catalogue, images


def is_missing(value):
    if value is None:
        return True
    if isinstance(value, (list, dict, tuple)):
        return False
    return bool(pd.isna(value))


@st.cache_data(show_spinner=False, ttl=3600)
def image_url_is_available(url):
    if not url or is_missing(url):
        return False

    if resolve_local_catalogue_image(url, Path(__file__).resolve().parent):
        return True

    try:
        request = Request(
            str(url),
            method="HEAD",
            headers={"User-Agent": "ProductRecommendationDashboard/1.0"},
        )
        with urlopen(request, timeout=4) as response:
            return (
                200 <= response.status < 400
                and response.headers.get_content_type().startswith("image/")
            )
    except (HTTPError, URLError, TimeoutError, ValueError):
        return False


def display_value(value):
    if is_missing(value):
        return "—"
    if isinstance(value, float) and value.is_integer():
        return f"{int(value):,}"
    if isinstance(value, (int, float)):
        return f"{value:,}"
    return str(value)


def get_value(row, column):
    if row is None or is_missing(row.get(column)):
        return "-"
    formatted = display_value(row.get(column))
    if column in {"price", "monthly_spend"}:
        return f"\u20b9{formatted}"
    return formatted


def format_discount(value):
    if is_missing(value):
        return "Not available"

    text = str(value).strip()
    if not text:
        return "Not available"
    if text.endswith("%"):
        text = text[:-1].strip()

    try:
        percentage = float(text)
    except (TypeError, ValueError):
        return "Not available"

    if not pd.notna(percentage):
        return "Not available"
    return f"{percentage:g}%"


def reset_customer_selection():
    st.session_state.selected_product_id = None
    st.session_state.recommendations = None
    st.session_state.recommendation_error = None
    st.session_state.recommendation_notice = None


PRODUCT_DISPLAY_DETAILS = {}


def show_product_card(product, rank=None, selected=False, button_key=None):
    with st.container(border=True):
        product_id = product.get("product_id")
        display_details = PRODUCT_DISPLAY_DETAILS.get(str(product_id), {})
        image_url = display_details.get("image_url") or product.get("image_url")
        category = product.get("category")
        fallback_url = (
            None
            if str(product_id) in PRODUCTS_WITHOUT_FALLBACK_IMAGES
            else FALLBACK_IMAGE_URLS.get(str(category))
        )

        if image_url_is_available(image_url):
            st.image(str(image_url), width="stretch")
        elif image_url_is_available(fallback_url):
            st.image(fallback_url, width="stretch")
        else:
            st.markdown(
                '<div class="image-placeholder">PRODUCT</div>',
                unsafe_allow_html=True,
            )

        if rank is not None:
            st.markdown(
                f'<div class="rank-label">TOP PICK&nbsp; #{rank}</div>',
                unsafe_allow_html=True,
            )

        match_status = display_details.get("match_status")
        product_name = display_details.get("product_name")
        if match_status == "Exact Match" and product_name and not is_missing(product_name):
            st.markdown(f"**{display_value(product_name)}**")

        st.markdown(
            f"**Product ID**  \n{get_value(product, 'product_id')}"
        )
        caption_parts = []
        if match_status:
            match_label = (
                match_status
                if match_status in {"Representative", "Exact Match"}
                else "Representative"
            )
            caption_parts.append(f"{match_label} image")
        caption_parts.append(get_value(product, "category"))
        subcategory = get_value(product, "subcategory")
        if subcategory != "-":
            caption_parts.append(subcategory)
        caption_parts.append(get_value(product, "brand"))
        st.caption(" | ".join(caption_parts))
        st.markdown(
            f"**Price:** {get_value(product, 'price')}  \n"
            f"**Rating:** {get_value(product, 'product_rating')}"
        )

        if rank is not None:
            st.markdown(
                f"**Discount:** {format_discount(product.get('discount'))}"
            )

        if button_key:
            label = "Selected" if selected else "Select"
            if st.button(
                label,
                key=button_key,
                type="primary",
                width="stretch",
            ):
                st.session_state.selected_product_id = product.get("product_id")
                st.session_state.recommendations = None
                st.session_state.recommendation_error = None
                st.session_state.recommendation_notice = None
                st.rerun()


st.markdown(
    """
    <style>
    :root {
        --navy: #101d35;
        --blue: #4778df;
        --blue-pale: #edf3ff;
        --ink: #19243a;
        --muted: #718096;
        --line: #e8edf4;
        --canvas: #f6f8fb;
    }

    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .app-header {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 1.8rem;
        padding: 1.25rem 1.5rem;
        color: white;
        background: var(--navy);
        border-radius: 18px;
        box-shadow: 0 12px 30px rgba(16, 29, 53, .12);
    }

    .header-copy {
        width: 100%;
        text-align: center;
    }

    .app-title {
        margin: 0;
        color: white;
        font-size: 40px;
        font-weight: 700;
        line-height: 1.2;
    }

    .app-subtitle {
        margin-top: .5rem;
        color: #cbd6e8;
        font-size: 17px;
        line-height: 1.4;
    }

    .account-pill {
        position: absolute;
        right: 1.5rem;
        flex: 0 0 auto;
        padding: .65rem .9rem;
        color: #eaf0fb;
        background: rgba(255, 255, 255, .1);
        border: 1px solid rgba(255, 255, 255, .14);
        border-radius: 999px;
        font-size: .85rem;
    }

    .section-heading {
        margin: 1.6rem 0 .35rem;
        color: var(--navy);
        font-size: 1.2rem;
        font-weight: 700;
    }

    .section-caption {
        margin: 0 0 .85rem;
        color: var(--muted);
        font-size: .9rem;
    }

    .info-label {
        margin-bottom: .25rem;
        color: var(--muted);
        font-size: .72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: .05em;
    }

    .info-value {
        color: var(--navy);
        font-size: 1rem;
        font-weight: 650;
    }

    .image-placeholder {
        display: flex;
        min-height: 135px;
        align-items: center;
        justify-content: center;
        margin-bottom: .9rem;
        color: #91a0b7;
        background: linear-gradient(135deg, #f3f6fb, #eaf0f8);
        border: 1px solid #e6ebf2;
        border-radius: 12px;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .12em;
    }

    [data-testid="stImage"] img {
        width: 100%;
        height: 150px;
        object-fit: contain;
        background: #f3f6fb;
        border-radius: 12px;
    }

    .rank-label {
        display: inline-block;
        margin-bottom: .55rem;
        padding: .28rem .55rem;
        color: #315eb9;
        background: var(--blue-pale);
        border-radius: 999px;
        font-size: .7rem;
        font-weight: 700;
        letter-spacing: .04em;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line);
        border-radius: 16px;
        background: white;
        box-shadow: 0 7px 20px rgba(16, 29, 53, .045);
    }

    .stButton > button {
        min-height: 2.6rem;
        border-radius: 10px;
        font-weight: 600;
    }

    [data-testid="stVerticalBlockBorderWrapper"] .stButton {
        margin-top: .65rem;
    }

    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="secondary"],
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="secondary"]:hover,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="secondary"]:focus,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="secondary"]:active,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-secondary"],
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-secondary"]:focus,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-secondary"]:active {
        color: #FFFFFF !important;
        background: #2563EB !important;
        border: 1px solid #2563EB !important;
        box-shadow: none;
        opacity: 1;
    }

    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="secondary"] *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="secondary"]:hover *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="secondary"]:focus *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="secondary"]:active *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-secondary"] *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-secondary"]:hover *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-secondary"]:focus *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-secondary"]:active * {
        color: #FFFFFF !important;
        opacity: 1;
    }

    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="primary"],
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="primary"]:hover,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="primary"]:focus,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="primary"]:active,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-primary"],
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-primary"]:hover,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-primary"]:focus,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-primary"]:active {
        color: #FFFFFF !important;
        background: #2563EB !important;
        border: 1px solid #2563EB !important;
        box-shadow: none;
        opacity: 1;
    }

    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="primary"] *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="primary"]:hover *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="primary"]:focus *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="primary"]:active *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-primary"] *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-primary"]:hover *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-primary"]:focus *,
    [data-testid="stVerticalBlockBorderWrapper"] .stButton > button[data-testid="stBaseButton-primary"]:active * {
        color: #FFFFFF !important;
        opacity: 1;
    }

    [data-testid="stSelectbox"] {
        margin-top: .25rem;
        padding: .25rem;
        background: white;
        border: 1px solid #dfe6ef;
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(16, 29, 53, .06);
    }

    [data-testid="stSelectbox"] [data-baseweb="select"] {
        background: white;
    }

    @media (max-width: 760px) {
        .block-container {
            padding: 1rem 1rem 2rem;
        }

        .app-header {
            align-items: center;
            padding: 1.25rem 1rem;
        }

        .app-title {
            font-size: 36px;
        }

        .app-subtitle {
            font-size: 16px;
        }

        .account-pill {
            position: static;
            display: none;
        }

        .image-placeholder {
            min-height: 100px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-header">
      <div class="header-copy">
        <div class="app-title">Product Recommendation System</div>
        <div class="app-subtitle">
          Discover products tailored to your shopping preferences.
        </div>
      </div>
      <div class="account-pill">Account&nbsp;&nbsp;⌄</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Demo data notice: customer profiles, purchase history, product attributes, "
    "and model training data are synthetic. Product images are representative "
    "category/brand visuals, not verified exact SKU photos. Model rankings are "
    "estimates from this synthetic dataset, not real-world buying probabilities."
)

try:
    data_frames = load_csv_files()
except Exception as exc:
    st.error(str(exc))
    st.stop()

customer_sources = [
    frame
    for frame in data_frames.values()
    if "customer_id" in frame.columns
]
product_sources = [
    frame
    for frame in data_frames.values()
    if "product_id" in frame.columns
]
history_sources = [
    frame
    for frame in data_frames.values()
    if {"customer_id", "product_id"}.issubset(frame.columns)
]

if not customer_sources or not product_sources or not history_sources:
    st.error(
        "Could not find customer, product, and purchase-history data in the "
        "available CSV files. The data must contain customer ID and product "
        "ID columns."
    )
    st.stop()

customer_frame = max(
    customer_sources,
    key=lambda frame: sum(
        column in frame.columns
        for column in (
            "age",
            "gender",
            "region",
            "customer_segment",
            "monthly_spend",
        )
    ),
)

product_frame = max(
    product_sources,
    key=lambda frame: sum(
        column in frame.columns
        for column in (
            "category",
            "brand",
            "price",
            "discount",
            "product_rating",
        )
    ),
)

history_frame = max(history_sources, key=len)

customers = customer_frame.dropna(
    subset=["customer_id"]
).drop_duplicates(subset=["customer_id"])

if customers.empty:
    st.error("The customer data does not contain any customer IDs.")
    st.stop()

st.markdown(
    '<div class="section-heading">Customer</div>',
    unsafe_allow_html=True,
)

customer_ids = customers["customer_id"].tolist()
customer_id_lookup = {str(value): value for value in customer_ids}
showcase_ids = [
    customer_id_lookup[customer_id]
    for customer_id in SHOWCASE_CUSTOMER_IDS
    if customer_id in customer_id_lookup
]
ordered_customer_ids = showcase_ids + [
    value
    for value in customer_ids
    if str(value) not in SHOWCASE_CUSTOMER_IDS
]
default_customer_id = customer_id_lookup.get(
    "C101778",
    ordered_customer_ids[0],
)

st.selectbox(
    "",
    options=ordered_customer_ids,
    index=ordered_customer_ids.index(default_customer_id),
    format_func=str,
    key="selected_customer_id",
    on_change=reset_customer_selection,
    label_visibility="collapsed",
)

customer_id = st.session_state.selected_customer_id
matching_customers = customers[
    customers["customer_id"].astype(str) == str(customer_id)
]
customer = (
    matching_customers.iloc[0]
    if not matching_customers.empty
    else None
)

st.markdown(
    '<div class="section-heading">Customer details</div>',
    unsafe_allow_html=True,
)

with st.container(border=True):
    detail_columns = st.columns(6)
    details = [
        ("Customer ID", "customer_id"),
        ("Age", "age"),
        ("Gender", "gender"),
        ("Region", "region"),
        ("Customer Segment", "customer_segment"),
        ("Monthly Spend", "monthly_spend"),
    ]

    for column, (label, key) in zip(detail_columns, details):
        with column:
            st.markdown(
                f'<div class="info-label">{label}</div>'
                f'<div class="info-value">{get_value(customer, key)}</div>',
                unsafe_allow_html=True,
            )

if "purchased" not in history_frame.columns:
    st.error("The purchase-history data must include a purchased flag.")
    st.stop()

actual_purchase_mask = history_frame["purchased"].astype(str).str.strip().str.lower().isin(
    {"1", "true", "yes"}
)
purchases = history_frame.loc[
    (history_frame["customer_id"].astype(str) == str(customer_id))
    & actual_purchase_mask
].copy()

catalog_frame = product_frame.dropna(
    subset=["product_id"]
).drop_duplicates(subset=["product_id"])

images_path = Path(__file__).resolve().parent / "product_images.csv"
if images_path.exists():
    try:
        image_mapping = canonicalize(
            pd.read_csv(images_path, dtype={"product_id": str})
        )
    except Exception as exc:
        st.error(f"Could not read product_images.csv: {exc}")
        st.stop()

    if not {"product_id", "image_url"}.issubset(image_mapping.columns):
        st.error(
            "product_images.csv must contain product_id and image_url columns."
        )
        st.stop()

    mapping_columns = ["product_id", "image_url"]
    mapping_columns.extend(
        column
        for column in ("product_name", "match_status")
        if column in image_mapping.columns
    )
    image_mapping = image_mapping[mapping_columns].copy()
    catalog_frame["product_id"] = catalog_frame["product_id"].astype(str)
    image_mapping["product_id"] = image_mapping["product_id"].astype(str)
    image_mapping["image_url"] = image_mapping["image_url"].astype("string").str.strip()

    if image_mapping["product_id"].duplicated().any():
        st.error("product_images.csv contains duplicate product IDs.")
        st.stop()

    if image_mapping["image_url"].isna().any() or image_mapping["image_url"].eq("").any():
        st.error("product_images.csv contains missing image URLs.")
        st.stop()

    if image_mapping["image_url"].duplicated().any():
        st.error("Each product must have a unique image URL.")
        st.stop()

    missing_product_ids = (
        set(catalog_frame["product_id"]) - set(image_mapping["product_id"])
    )
    if missing_product_ids:
        st.error(
            "product_images.csv is missing image mappings for "
            f"{len(missing_product_ids)} products."
        )
        st.stop()

    PRODUCT_DISPLAY_DETAILS = {
        str(row["product_id"]): {
            "product_name": (
                str(row["product_name"]).strip()
                if "product_name" in image_mapping.columns
                and not is_missing(row.get("product_name"))
                else ""
            ),
            "image_url": str(row["image_url"]),
            "match_status": (
                str(row["match_status"]).strip()
                if "match_status" in image_mapping.columns
                and not is_missing(row.get("match_status"))
                else ""
            ),
        }
        for _, row in image_mapping.iterrows()
    }

    catalog_frame = catalog_frame.drop(
        columns=["image_url"], errors="ignore"
    ).merge(
        image_mapping[["product_id", "image_url"]],
        on="product_id",
        how="left",
    )
else:
    st.warning(
        "product_images.csv was not found. Category fallback images will be used."
    )
    catalog_frame["image_url"] = pd.NA

product_columns = [
    column
    for column in (
        "category",
        "subcategory",
        "product_name",
        "brand",
        "price",
        "discount",
        "product_rating",
        "image_url",
    )
    if column in catalog_frame.columns
]

if not purchases.empty and product_columns:
    purchases = purchases.merge(
        catalog_frame[["product_id"] + product_columns],
        on="product_id",
        how="left",
        suffixes=("", "_catalog"),
    )

    for column in product_columns:
        catalog_column = f"{column}_catalog"
        if catalog_column in purchases.columns:
            if column not in purchases.columns:
                purchases[column] = purchases[catalog_column]
            else:
                purchases[column] = purchases[column].combine_first(
                    purchases[catalog_column]
                )

history_heading, view_all = st.columns([5, 1])

with history_heading:
    st.markdown(
        '<div class="section-heading">Your Purchase History</div>',
        unsafe_allow_html=True,
    )

with view_all:
    st.markdown("<div style='height: 1.8rem'></div>", unsafe_allow_html=True)
    st.caption("View all →")

st.markdown(
    '<div class="section-caption">'
    "Choose a previously purchased product to explore similar items."
    "</div>",
    unsafe_allow_html=True,
)

if purchases.empty:
    st.info("No purchase history is available for this customer.")
else:
    selected_id = st.session_state.get("selected_product_id")
    purchase_columns = st.columns(3)

    for index, (_, product) in enumerate(purchases.iterrows()):
        product_id = product.get("product_id")
        is_selected = (
            selected_id is not None
            and str(selected_id) == str(product_id)
        )

        with purchase_columns[index % 3]:
            show_product_card(
                product,
                selected=is_selected,
                button_key=f"select_{index}_{normalize_name(product_id)}",
            )

selected_id = st.session_state.get("selected_product_id")
selected_product = None

if selected_id is not None:
    selected_rows = purchases[
        purchases["product_id"].astype(str) == str(selected_id)
    ]
    if not selected_rows.empty:
        selected_product = selected_rows.iloc[0]

st.markdown(
    '<div class="section-heading">Similar to your selection</div>',
    unsafe_allow_html=True,
)

if selected_product is None:
    st.caption("Select a product from your purchase history to continue.")
else:
    selected_product_name = get_value(selected_product, "product_name")
    st.markdown(
        f"<div style='text-align:center;'>"
        f"<strong>Selected:</strong> {selected_product_name} "
        f"| Product ID {get_value(selected_product, 'product_id')} "
        f"| {get_value(selected_product, 'category')} "
        f"| {get_value(selected_product, 'brand')}"
        f"</div>",
        unsafe_allow_html=True,
    )

    left_space, find_button, right_space = st.columns([1, 2, 1])
    with find_button:
        if st.button(
            "Find Similar",
            type="primary",
            width="stretch",
        ):
            try:
                with st.spinner("Finding similar products..."):
                    purchased_ids = set(
                        purchases["product_id"].astype(str)
                    )
                    selected_product_id = str(
                        selected_product["product_id"]
                    )
                    catalog_product_ids = catalog_frame["product_id"].astype(str)
                    in_stock = (
                        catalog_frame["stock_status"]
                        .astype(str)
                        .str.strip()
                        .str.casefold()
                        .eq("in stock")
                    )
                    related_products = catalog_frame.loc[
                        catalog_frame["category"].eq(
                            selected_product["category"]
                        )
                        & in_stock
                        & ~catalog_product_ids.isin(
                            purchased_ids | {selected_product_id}
                        )
                    ].drop_duplicates(subset=["product_id"]).copy()
                    recommendation_products = add_model_discount_feature(
                        related_products
                    )

                    customer_details = {
                        "customer_id": customer_id,
                        "age": customer["age"],
                        "region": customer["region"],
                        "gender": customer["gender"],
                        "customer_segment": customer["customer_segment"],
                        "monthly_spend": customer["monthly_spend"],
                    }

                    if recommend_products is None:
                        raise RuntimeError(
                            "Could not import recommend_products from "
                            f"recommendation.py: {RECOMMENDATION_IMPORT_ERROR}"
                        )

                    if recommendation_products is None:
                        st.session_state.recommendations = pd.DataFrame()
                        st.session_state.recommendation_error = None
                        st.session_state.recommendation_notice = (
                            "Similar products are unavailable because the source "
                            "data does not include the discount_pct feature "
                            "required by the existing model."
                        )
                    else:
                        recommendations = recommend_products(
                            customer_details,
                            recommendation_products,
                        )

                        if not isinstance(recommendations, pd.DataFrame):
                            recommendations = pd.DataFrame(recommendations)

                        recommendation_ids = recommendations["product_id"].astype(str)
                        recommendation_in_stock = (
                            recommendations["stock_status"]
                            .astype(str)
                            .str.strip()
                            .str.casefold()
                            .eq("in stock")
                        )
                        recommendations = recommendations.loc[
                            recommendations["category"].eq(
                                selected_product["category"]
                            )
                            & recommendation_in_stock
                            & ~recommendation_ids.isin(
                                purchased_ids | {selected_product_id}
                            )
                        ].drop_duplicates(subset=["product_id"]).head(5)

                        st.session_state.recommendations = recommendations
                        st.session_state.recommendation_error = None
                        st.session_state.recommendation_notice = None

            except Exception as exc:
                st.session_state.recommendations = None
                st.session_state.recommendation_error = str(exc)
                st.session_state.recommendation_notice = None

if st.session_state.get("recommendation_notice"):
    st.info(st.session_state.recommendation_notice)
if st.session_state.get("recommendation_error"):
    st.error(st.session_state.recommendation_error)

recommendations = st.session_state.get("recommendations")

if recommendations is not None:
    st.markdown(
        '<div class="section-heading">Top picks for you</div>',
        unsafe_allow_html=True,
    )

    if recommendations.empty:
        st.info("No similar products were returned for this selection.")
    else:
        recommendation_columns = st.columns(5)

        for rank, (_, product) in enumerate(
            recommendations.head(5).iterrows(),
            start=1,
        ):
            with recommendation_columns[rank - 1]:
                show_product_card(product, rank=rank)

st.divider()
st.markdown(
    '<div class="section-heading">Real Product Catalogue — Browse Only</div>',
    unsafe_allow_html=True,
)
st.info(
    "This catalogue is separate from the demo recommender. Existing customer "
    "profiles, purchase history, and recommendations are synthetic and are "
    "not linked to these real products."
)

try:
    real_catalogue, real_image_mapping = load_real_catalogue()
except Exception as exc:
    st.error(f"Could not load the separate real-product catalogue: {exc}")
else:
    categories = real_catalogue["category"].drop_duplicates().tolist()
    selected_category = st.selectbox(
        "Browse category",
        categories,
        key="real_catalogue_category",
    )
    visible_products = real_catalogue[
        real_catalogue["category"] == selected_category
    ]
    image_details = real_image_mapping.set_index("product_id")
    catalogue_columns = st.columns(3)

    for index, (_, product) in enumerate(visible_products.iterrows()):
        with catalogue_columns[index % len(catalogue_columns)]:
            with st.container(border=True):
                image = image_details.loc[product["product_id"]]
                image_source = catalogue_image_source(
                    image,
                    Path(__file__).resolve().parent,
                )
                if image_source:
                    st.image(str(image_source), width="stretch")
                else:
                    st.info("Image unavailable: no verified image URL is recorded.")
                if image["match_status"] != "Unverified":
                    st.caption(
                        f"Image verified as {image['match_status']} "
                        f"on {image['verification_date']}."
                    )
                    if image["source_page"]:
                        st.markdown(
                            f"[Image source]({image['source_page']})",
                            unsafe_allow_html=False,
                        )
                st.markdown(f"**{product['product_name']}**")
                st.caption(
                    f"{product['category']} | {product['subcategory']} | "
                    f"{product['brand']}"
                )

                #streamlit run app.py