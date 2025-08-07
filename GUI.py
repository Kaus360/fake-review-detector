# === gui_app.py ===
import sys
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QTextEdit, QPushButton, QVBoxLayout, QHBoxLayout, QFrame
)
from PyQt5.QtGui import QFont, QColor, QPalette
from PyQt5.QtCore import Qt
from model import load_all_models, combined_prediction

class SciFiReviewClassifier(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🛸 FAKE REVIEW SCANNER 9000")
        self.setGeometry(300, 100, 700, 600)
        self.setStyleSheet("background-color: #0d0d0d; color: #33FFDD;")
        self.setup_ui()

        self.model_main, self.vec_main, self.model_stylo, self.vec_stylo = load_all_models()

    def setup_ui(self):
        layout = QVBoxLayout()

        # Header
        title = QLabel("\n🔍 Enter Suspicious Review Text")
        title.setFont(QFont("Consolas", 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # Text Input Area
        self.input_box = QTextEdit()
        self.input_box.setFont(QFont("Consolas", 12))
        self.input_box.setStyleSheet("background-color: #1a1a1a; color: #00FFAA; border: 2px solid #00FFAA;")
        layout.addWidget(self.input_box)

        # Buttons
        button_layout = QHBoxLayout()

        self.scan_button = QPushButton("⚡ SCAN NOW")
        self.scan_button.setFont(QFont("Consolas", 13, QFont.Bold))
        self.scan_button.setStyleSheet("background-color: #00FFAA; color: black; padding: 8px; border-radius: 10px;")
        self.scan_button.clicked.connect(self.predict_review)
        button_layout.addWidget(self.scan_button)

        self.reset_button = QPushButton("🔄 RESET")
        self.reset_button.setFont(QFont("Consolas", 13, QFont.Bold))
        self.reset_button.setStyleSheet("background-color: #ff4444; color: white; padding: 8px; border-radius: 10px;")
        self.reset_button.clicked.connect(self.reset_fields)
        button_layout.addWidget(self.reset_button)

        layout.addLayout(button_layout)

        # Output Display
        self.result_frame = QFrame()
        self.result_frame.setStyleSheet("background-color: #1f1f1f; border: 1px solid #444;")
        self.result_layout = QVBoxLayout()
        self.result_label = QLabel("\nAwaiting scan...")
        self.result_label.setFont(QFont("Courier", 11))
        self.result_label.setWordWrap(True)
        self.result_label.setTextFormat(Qt.RichText)
        self.result_layout.addWidget(self.result_label)
        self.result_frame.setLayout(self.result_layout)
        layout.addWidget(self.result_frame)

        self.setLayout(layout)

    def predict_review(self):
        text = self.input_box.toPlainText().strip()
        if text:
            result = combined_prediction(
                text, self.model_main, self.vec_main, self.model_stylo, self.vec_stylo
            )
            display = (
                f"<b>🧠 Probable Classification:</b> {result['final_label']}<br>"
                f"<b>🔹 Main Model:</b> {result['main_model']} ({result['main_prob']}%)<br>"
                f"<b>🔸 Stylometric Model:</b> {result['stylo_model']} ({result['stylo_prob']}%)<br>"
                f"<b>📊 Combined Confidence Score:</b> {result['combined_score']}%<br>"
                f"<b>🌐 Guessed Source:</b> {result['source']}"
            )
            self.result_label.setText(f"<div style='line-height:1.6;'>{display}</div>")

    def reset_fields(self):
        self.input_box.clear()
        self.result_label.setText("\nAwaiting scan...")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    sci_fi_gui = SciFiReviewClassifier()
    sci_fi_gui.show()
    sys.exit(app.exec_())
