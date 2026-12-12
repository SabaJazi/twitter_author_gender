import glob
import re
from pathlib import Path
import pandas as pd


def load_emoji_dict(emoji_file: Path) -> dict[str, str]:
    """Load UTF-8 byte sequence to text description mappings from emojies.txt."""
    df_emoji = pd.read_csv(emoji_file, sep=r"\s+", quotechar='"')
    return dict(zip(df_emoji["Bytes"], df_emoji["Description"]))


def remove_urls(text: str) -> str:
    url_pattern = re.compile(r"https?://\S+|www\.\S+")
    return url_pattern.sub(r"", text)


def deEmojify(text: str, emoji_map: dict[str, str]) -> str:
    """Exact emoji byte-to-description substitution used in the published experiments."""
    text = remove_urls(str(text))
    text = text.upper().replace("X", "x")
    for key, value in emoji_map.items():
        text = text.replace(key, value)
    return text


def build_datasets(raw_dir: Path, out_dir: Path, emoji_file: Path) -> None:
    """Merge male/female shards, filter retweets, and save dataset splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    emoji_map = load_emoji_dict(emoji_file)

    male_files = glob.glob(str(raw_dir / "male" / "*.csv"))
    female_files = glob.glob(str(raw_dir / "female" / "*.csv"))

    m_frame = pd.concat((pd.read_csv(f, index_col=None, header=0) for f in male_files), ignore_index=True)
    f_frame = pd.concat((pd.read_csv(f, index_col=None, header=0) for f in female_files), ignore_index=True)

    f_frame["label"] = "Female"
    m_frame["label"] = "Male"

    result_train = pd.concat([f_frame, m_frame], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    result_train.to_csv(out_dir / "train.csv", index=False)

    # Filter out retweets (b'RT ...) as in train_no_rt.csv
    df_no_rt = result_train[~result_train["tweet"].astype(str).str.contains(r"b'RT")].copy()
    df_no_rt["tweet_demojified"] = df_no_rt["tweet"].apply(lambda x: deEmojify(x, emoji_map))
    df_no_rt.to_csv(out_dir / "train_no_rt.csv", index=False)


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    build_datasets(base / "data" / "raw", base / "data", base / "data" / "emojies.txt")