import csv
import io
import math
import os
import pickle
from collections import Counter
from pathlib import Path
from typing import TypedDict, cast

import joblib
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


MODEL_PATH = Path(__file__).with_name("sentiment_model.joblib")
TRAINING_DATA_PATH = Path(__file__).with_name("training_data.csv")
MODEL_FORMAT_VERSION = 1


class Evaluation(TypedDict):
    macro_f1: float
    accuracy: float
    report: dict[str, object]
    row_count: int
    ignored_rows: int


class SavedModel(TypedDict):
    format_version: int
    model: Pipeline
    evaluation: Evaluation
    training_file: str
    text_column: str
    label_column: str


def read_csv_file(contents: bytes) -> tuple[list[str], list[dict[str, str]]]:
    text = contents.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    original_headers = reader.fieldnames or []
    headers = [header.strip() for header in original_headers if header]
    if not headers:
        raise ValueError("CSV cần có dòng tiêu đề cột.")
    if len(headers) != len(original_headers):
        raise ValueError("Tên cột trong CSV không được để trống.")
    if len(set(headers)) != len(headers):
        raise ValueError("Tên các cột trong CSV phải khác nhau.")

    rows = []
    for row in reader:
        rows.append(
            {
                header: (row.get(original) or "").strip()
                for original, header in zip(original_headers, headers)
            }
        )
    if not rows:
        raise ValueError("CSV không có dòng dữ liệu.")
    return headers, rows


def prepare_training_data(
    rows: list[dict[str, str]], text_column: str, label_column: str
) -> tuple[list[str], list[str], int]:
    texts = []
    labels = []
    ignored_rows = 0
    for row in rows:
        text = row.get(text_column, "").strip()
        label = row.get(label_column, "").strip()
        if not text or not label:
            ignored_rows += 1
            continue
        texts.append(text)
        labels.append(label)

    label_counts = Counter(labels)
    if len(label_counts) < 2:
        raise ValueError("Cần ít nhất 2 nhãn cảm xúc khác nhau.")
    if min(label_counts.values()) < 2:
        raise ValueError("Mỗi nhãn cần ít nhất 2 bình luận để đánh giá mô hình.")
    return texts, labels, ignored_rows


def extract_training_rows(
    rows: list[dict[str, str]], text_column: str, label_column: str
) -> tuple[list[dict[str, str]], int]:
    records = []
    ignored_rows = 0
    for row in rows:
        comment = row.get(text_column, "").strip()
        label = row.get(label_column, "").strip()
        if not comment or not label:
            ignored_rows += 1
            continue
        records.append({"comment": comment, "label": label})
    return records, ignored_rows


def load_training_store() -> list[dict[str, str]]:
    if not TRAINING_DATA_PATH.is_file():
        return []
    headers, rows = read_csv_file(TRAINING_DATA_PATH.read_bytes())
    if not {"comment", "label"}.issubset(headers):
        raise ValueError("Kho dữ liệu cần có hai cột comment và label.")
    records, _ = extract_training_rows(rows, "comment", "label")
    return records


def merge_training_rows(
    existing_rows: list[dict[str, str]], incoming_rows: list[dict[str, str]]
) -> tuple[list[dict[str, str]], int, int]:
    merged_rows = list(existing_rows)
    labels_by_comment: dict[str, str] = {}

    for row in existing_rows:
        comment = " ".join(row["comment"].split()).casefold()
        label = row["label"]
        previous_label = labels_by_comment.get(comment)
        if previous_label is not None and previous_label != label:
            raise ValueError(
                "Kho dữ liệu hiện có chứa bình luận trùng nội dung nhưng khác nhãn."
            )
        labels_by_comment[comment] = label

    added_rows = 0
    duplicate_rows = 0
    conflicting_comments = set()
    for row in incoming_rows:
        comment = row["comment"]
        label = row["label"]
        key = " ".join(comment.split()).casefold()
        previous_label = labels_by_comment.get(key)
        if previous_label is not None:
            if previous_label != label:
                conflicting_comments.add(key)
            else:
                duplicate_rows += 1
            continue
        labels_by_comment[key] = label
        merged_rows.append({"comment": comment, "label": label})
        added_rows += 1

    if conflicting_comments:
        raise ValueError(
            f"Có {len(conflicting_comments)} bình luận đã tồn tại nhưng mang nhãn "
            "khác. Không gộp tự động; hãy sửa nhãn trong CSV rồi thử lại."
        )
    return merged_rows, added_rows, duplicate_rows


def save_training_store(rows: list[dict[str, str]]) -> None:
    temporary_path = TRAINING_DATA_PATH.with_name(".training_data.csv.tmp")
    with temporary_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["comment", "label"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, TRAINING_DATA_PATH)


def build_classifier() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=1,
                    max_features=100_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1_000, class_weight="balanced"),
            ),
        ]
    )


def train_classifier(
    texts: list[str], labels: list[str]
) -> tuple[Pipeline, float, float, dict[str, dict[str, float] | float]]:
    class_count = len(set(labels))
    test_count = max(class_count, math.ceil(len(labels) * 0.2))
    if len(labels) - test_count < class_count:
        raise ValueError("Dữ liệu quá ít để chia tập huấn luyện và đánh giá.")

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_count,
        random_state=42,
        stratify=labels,
    )
    evaluation_model = build_classifier()
    evaluation_model.fit(x_train, y_train)
    predictions = evaluation_model.predict(x_test)

    macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )

    final_model = build_classifier()
    final_model.fit(texts, labels)
    return final_model, macro_f1, accuracy, report


def predict_with_confidence(model: Pipeline, texts: list[str]) -> tuple[list[str], list[float]]:
    predictions = model.predict(texts)
    probabilities = model.predict_proba(texts)
    confidences = probabilities.max(axis=1)
    return predictions.tolist(), confidences.tolist()


def load_saved_model() -> SavedModel | None:
    if not MODEL_PATH.is_file():
        return None

    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict) or artifact.get("format_version") != MODEL_FORMAT_VERSION:
        raise ValueError("Tệp mô hình đã lưu không đúng định dạng.")

    model = artifact.get("model")
    evaluation = artifact.get("evaluation")
    if not isinstance(model, Pipeline) or not isinstance(evaluation, dict):
        raise ValueError("Tệp mô hình đã lưu bị thiếu dữ liệu cần thiết.")
    if not all(
        isinstance(evaluation.get(key), expected_type)
        for key, expected_type in (
            ("macro_f1", (int, float)),
            ("accuracy", (int, float)),
            ("report", dict),
            ("row_count", int),
            ("ignored_rows", int),
        )
    ):
        raise ValueError("Thông tin đánh giá trong tệp mô hình không hợp lệ.")
    return cast(SavedModel, artifact)


def save_model(model: SavedModel) -> None:
    temporary_path = MODEL_PATH.with_name(f".{MODEL_PATH.name}.tmp")
    joblib.dump(model, temporary_path)
    os.replace(temporary_path, MODEL_PATH)


st.set_page_config(page_title="Phân loại cảm xúc tiếng Việt", page_icon="💬")
st.title("Phân loại cảm xúc bình luận tiếng Việt")
st.write(
    "Huấn luyện bằng CSV có gán nhãn, sau đó phân tích bình luận riêng lẻ "
    "hoặc cả tệp CSV. Mô hình được lưu cục bộ để dùng lại ở lần mở sau."
)
st.caption(
    "Mô hình dùng TF-IDF ký tự và Logistic Regression. Điểm đánh giá được tính "
    "trên một tập kiểm tra tách riêng; kết quả còn phụ thuộc vào dữ liệu của bạn."
)

if "saved_model" not in st.session_state:
    st.session_state["saved_model"] = None
    st.session_state["model_load_error"] = None
    st.session_state["model_save_error"] = None
    st.session_state["model_origin"] = None
    try:
        st.session_state["saved_model"] = load_saved_model()
    except (
        OSError,
        EOFError,
        ValueError,
        pickle.UnpicklingError,
        ImportError,
        AttributeError,
    ) as error:
        st.session_state["model_load_error"] = str(error)
    else:
        if st.session_state["saved_model"] is not None:
            st.session_state["model_origin"] = "disk"

if st.session_state["model_load_error"]:
    st.error(
        "Không thể nạp mô hình đã lưu. Hãy tải CSV và huấn luyện lại. "
        f"Chi tiết: {st.session_state['model_load_error']}"
    )

training_store_error = None
try:
    existing_training_rows = load_training_store()
except (OSError, UnicodeDecodeError, csv.Error, ValueError) as error:
    existing_training_rows = []
    training_store_error = str(error)

st.header("1. Dữ liệu huấn luyện tích lũy")
if training_store_error:
    st.error(
        "Không đọc được kho dữ liệu đã lưu; không thể thêm dữ liệu mới để tránh "
        f"ghi đè. Chi tiết: {training_store_error}"
    )
else:
    st.info(
        f"Kho hiện có {len(existing_training_rows)} bình luận đã gán nhãn. "
        "Dữ liệu mới sẽ được gộp vào kho này."
    )

st.download_button(
    "Tải mẫu tiêu đề CSV",
    data="comment,label\n",
    file_name="mau_du_lieu_cam_xuc.csv",
    mime="text/csv",
)
training_file = st.file_uploader(
    "Chọn CSV mới có cột bình luận và cột cảm xúc",
    type=["csv"],
    key="training_csv",
)

incoming_rows: list[dict[str, str]] = []
ignored_upload_rows = 0
upload_text_column = "comment"
upload_label_column = "label"
training_upload_valid = False

if training_file is not None:
    try:
        training_headers, uploaded_rows = read_csv_file(training_file.getvalue())
    except UnicodeDecodeError:
        st.error("Không đọc được bảng mã. Hãy lưu CSV với mã hóa UTF-8.")
    except (csv.Error, ValueError) as error:
        st.error(str(error))
    else:
        if len(training_headers) < 2:
            st.error("CSV cần có cột bình luận và cột nhãn cảm xúc.")
        else:
            upload_text_column = st.selectbox(
                "Cột bình luận", training_headers
            )
            label_options = [
                header for header in training_headers if header != upload_text_column
            ]
            upload_label_column = st.selectbox(
                "Cột nhãn cảm xúc", label_options
            )
            incoming_rows, ignored_upload_rows = extract_training_rows(
                uploaded_rows, upload_text_column, upload_label_column
            )
            training_upload_valid = True

train_uploaded = False
if training_file is not None and training_upload_valid:
    train_uploaded = st.button(
        "Gộp dữ liệu mới và huấn luyện",
        type="primary",
        disabled=training_store_error is not None,
    )

train_from_store = False
if training_file is None:
    train_from_store = st.button(
        "Huấn luyện lại từ kho dữ liệu tích lũy",
        disabled=not existing_training_rows or training_store_error is not None,
    )

if train_uploaded or train_from_store:
    if train_uploaded:
        rows_to_add = incoming_rows
        ignored_rows = ignored_upload_rows
        training_file_name = training_file.name
        text_column = upload_text_column
        label_column = upload_label_column
    else:
        rows_to_add = []
        ignored_rows = 0
        training_file_name = "Kho dữ liệu tích lũy"
        text_column = "comment"
        label_column = "label"

    try:
        merged_rows, added_rows, duplicate_rows = merge_training_rows(
            existing_training_rows, rows_to_add
        )
        texts, labels, ignored_store_rows = prepare_training_data(
            merged_rows, "comment", "label"
        )
        model, macro_f1, accuracy, report = train_classifier(texts, labels)
    except ValueError as error:
        st.error(str(error))
    else:
        evaluation: Evaluation = {
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "report": report,
            "row_count": len(texts),
            "ignored_rows": ignored_rows + ignored_store_rows,
        }
        saved_model: SavedModel = {
            "format_version": MODEL_FORMAT_VERSION,
            "model": model,
            "evaluation": evaluation,
            "training_file": training_file_name,
            "text_column": text_column,
            "label_column": label_column,
        }
        try:
            save_training_store(merged_rows)
        except OSError as error:
            st.error(
                "Không lưu được kho dữ liệu; mô hình cũ được giữ nguyên. "
                f"Chi tiết: {error}"
            )
        else:
            st.session_state["saved_model"] = saved_model
            st.session_state["model_load_error"] = None
            st.session_state["corpus_message"] = (
                f"Đã thêm {added_rows} bình luận mới, bỏ qua {duplicate_rows} "
                f"dòng trùng. Kho hiện có {len(merged_rows)} bình luận."
            )
            try:
                save_model(saved_model)
            except OSError as error:
                st.session_state["model_origin"] = "session"
                st.session_state["model_save_error"] = str(error)
            else:
                st.session_state["model_origin"] = "disk"
                st.session_state["model_save_error"] = None

if st.session_state.get("corpus_message"):
    st.success(st.session_state["corpus_message"])

model_artifact = st.session_state["saved_model"]
if model_artifact is None:
    st.info(
        "Chưa có mô hình. Hãy tải CSV có cột bình luận và nhãn, ví dụ "
        "`comment,label`; mỗi nhãn cần ít nhất 2 bình luận."
    )
    st.stop()

if st.session_state["model_save_error"]:
    st.error(
        "Mô hình dùng được trong phiên này nhưng chưa lưu được xuống ổ đĩa. "
        f"Chi tiết: {st.session_state['model_save_error']}"
    )
elif st.session_state["model_origin"] == "disk":
    st.success("Đang dùng mô hình đã lưu trên máy; mô hình sẽ được nạp lại lần sau.")
else:
    st.success("Đang dùng mô hình vừa huấn luyện trong phiên hiện tại.")

model = model_artifact["model"]
evaluation = model_artifact["evaluation"]
st.caption(
    f"Nguồn huấn luyện: {model_artifact['training_file']} — "
    f"{evaluation['row_count']} bình luận."
)
st.caption(f"Tệp mô hình lưu tại: {MODEL_PATH}")
if evaluation["ignored_rows"]:
    st.warning(
        f"Đã bỏ qua {evaluation['ignored_rows']} dòng thiếu bình luận hoặc nhãn."
    )
metric_col1, metric_col2 = st.columns(2)
metric_col1.metric("Macro-F1 (tập kiểm tra)", f"{evaluation['macro_f1']:.3f}")
metric_col2.metric("Accuracy (tập kiểm tra)", f"{evaluation['accuracy']:.3f}")
st.write("Báo cáo theo nhãn")
st.json(evaluation["report"])

st.header("2. Phân tích một bình luận")
single_comment = st.text_area("Nhập bình luận", key="single_comment")
if st.button("Phân tích bình luận"):
    if not single_comment.strip():
        st.warning("Hãy nhập nội dung bình luận trước.")
    else:
        labels, confidences = predict_with_confidence(model, [single_comment.strip()])
        st.write(f"**Cảm xúc dự đoán:** {labels[0]}")
        st.write(f"Độ tin cậy của mô hình: {confidences[0]:.1%}")

st.header("3. Phân tích hàng loạt từ CSV")
prediction_file = st.file_uploader(
    "Chọn CSV chứa các bình luận cần phân tích",
    type=["csv"],
    key="prediction_csv",
)
if prediction_file is not None:
    try:
        prediction_headers, prediction_rows = read_csv_file(
            prediction_file.getvalue()
        )
    except UnicodeDecodeError:
        st.error("Không đọc được bảng mã. Hãy lưu CSV với mã hóa UTF-8.")
        st.stop()
    except (csv.Error, ValueError) as error:
        st.error(str(error))
        st.stop()

    prediction_column = st.selectbox(
        "Cột chứa bình luận cần phân tích", prediction_headers
    )
    if st.button("Phân tích CSV"):
        texts = [row.get(prediction_column, "").strip() for row in prediction_rows]
        valid_indices = [index for index, text in enumerate(texts) if text]
        output_rows = [dict(row) for row in prediction_rows]
        if valid_indices:
            labels, confidences = predict_with_confidence(
                model, [texts[index] for index in valid_indices]
            )
            for index, label, confidence in zip(
                valid_indices, labels, confidences
            ):
                output_rows[index]["predicted_sentiment"] = label
                output_rows[index]["confidence"] = f"{confidence:.4f}"
        for index, text in enumerate(texts):
            if not text:
                output_rows[index]["predicted_sentiment"] = ""
                output_rows[index]["confidence"] = ""

        if len(valid_indices) != len(texts):
            st.warning(
                f"Đã để trống kết quả cho {len(texts) - len(valid_indices)} "
                "dòng không có bình luận."
            )
        st.dataframe(output_rows)
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)
        st.download_button(
            "Tải kết quả CSV",
            data=output.getvalue().encode("utf-8-sig"),
            file_name="ket_qua_phan_loai_cam_xuc.csv",
            mime="text/csv",
        )
