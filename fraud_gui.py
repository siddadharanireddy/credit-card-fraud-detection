import tkinter as tk
from tkinter import filedialog, Text, Scrollbar, END
import matplotlib.pyplot as plt
from fraud_model import FraudDetectionModel


class FraudApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Credit Card Fraud Detection - Advanced")
        self.root.geometry("1200x700")
        self.filename = None
        self.model = None
        self.results = None

        # Title
        title = tk.Label(root, text="Credit Card Fraud Detection System",
                         bg="greenyellow", fg="dodgerblue", font=("times", 18, "bold"))
        title.pack(fill=tk.X, pady=10)

        # Text box
        self.text = Text(root, height=25, width=140, font=("times", 12))
        self.text.pack(pady=20)
        scroll = Scrollbar(self.text)
        self.text.configure(yscrollcommand=scroll.set)

        # Buttons
        btn_frame = tk.Frame(root)
        btn_frame.pack()

        tk.Button(btn_frame, text="Upload Dataset", command=self.upload, font=("times", 14, "bold")).grid(row=0, column=0, padx=10)
        tk.Button(btn_frame, text="Train Models", command=self.train, font=("times", 14, "bold")).grid(row=0, column=1, padx=10)
        tk.Button(btn_frame, text="Show Feature Importance", command=self.feature_importance, font=("times", 14, "bold")).grid(row=0, column=2, padx=10)
        tk.Button(btn_frame, text="Exit", command=root.quit, font=("times", 14, "bold")).grid(row=0, column=3, padx=10)

    def upload(self):
        self.filename = filedialog.askopenfilename(initialdir="dataset", title="Select Dataset")
        self.text.delete("1.0", END)
        self.text.insert(END, f"Dataset Loaded: {self.filename}\n")

    def train(self):
        if not self.filename:
            self.text.insert(END, "⚠ Please upload a dataset first!\n")
            return

        self.model = FraudDetectionModel(self.filename)
        total, train_size, test_size = self.model.load_data()
        self.results = self.model.train_models()

        self.text.insert(END, f"Dataset size (sampled): {total}\nTrain size: {train_size}\nTest size: {test_size}\n\n")
        for name, metrics in self.results.items():
            self.text.insert(END, f"===== {name} =====\n")
            self.text.insert(END, f"Accuracy: {metrics['accuracy']:.2f}%\n")
            self.text.insert(END, f"ROC-AUC: {metrics['roc_auc']:.3f}\n")
            self.text.insert(END, f"Confusion Matrix:\n{metrics['confusion_matrix']}\n")
            self.text.insert(END, f"Classification Report:\n{metrics['classification_report']}\n\n")

    def feature_importance(self):
        if not self.model:
            self.text.insert(END, "⚠ Train Random Forest first!\n")
            return
        importances = self.model.get_feature_importance()
        plt.bar(range(len(importances)), importances)
        plt.title("Feature Importance (Random Forest)")
        plt.show()


if __name__ == "__main__":
    root = tk.Tk()
    app = FraudApp(root)
    root.configure(bg="LightSkyBlue")
    root.mainloop()
