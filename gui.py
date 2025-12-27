import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

class CatDogGUI(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Cat vs Dog Classifier")
        self.geometry("700x520")
        self.resizable(False, False)

        bg_image = Image.open("photo.jpg")
        bg_image = bg_image.resize((700, 520))
        self.bg_photo = ImageTk.PhotoImage(bg_image)

        canvas = tk.Canvas(self, width=700, height=520)
        canvas.pack(fill="both", expand=True)
        canvas.create_image(0, 0, image=self.bg_photo, anchor="nw")

        self.title_label = tk.Label(
            self,
            text="Select an image to see if it's a Cat or a Dog",
            font=("Segoe UI Semibold", 22),
            bg="white",
            fg="black"
        )
        canvas.create_window(350, 40, window=self.title_label)

        self.preview_label = tk.Label(self, bg="white", bd=3, relief="ridge")
        canvas.create_window(350, 220, window=self.preview_label, width=260, height=260)

        self.browse_btn = tk.Button(
            self,
            text="Browse Image",
            font=("Segoe UI", 12, "bold"),
            bg="#4CAF50",
            fg="white",
            command=self.browse_image
        )
        canvas.create_window(200, 450, window=self.browse_btn, width=150, height=40)

        self.search_btn = tk.Button(
            self,
            text="Classify",
            font=("Segoe UI", 12, "bold"),
            bg="#2196F3",
            fg="white",
            command=self.classify_image
        )
        canvas.create_window(500, 450, window=self.search_btn, width=150, height=40)

        self.model = tf.keras.models.load_model("cat_dog_model.h5")

        self.selected_image_path = None

    def browse_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg;*.jpeg;*.png")]
        )

        if not file_path:
            return

        self.selected_image_path = file_path

        img = Image.open(file_path)
        img = img.resize((250, 250))
        self.preview_img = ImageTk.PhotoImage(img)

        self.preview_label.config(image=self.preview_img)

    def classify_image(self):
        if not self.selected_image_path:
            messagebox.showwarning("No image", "Please select an image first!")
            return

        img_path = self.selected_image_path
        img = image.load_img(img_path, target_size=(150, 150))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = self.model.predict(img_array)[0][0]

        if prediction > 0.5:
            messagebox.showinfo("Result", "🐶 This is a DOG!")
        else:
            messagebox.showinfo("Result", "🐱 This is a CAT!")

if __name__ == "__main__":
    app = CatDogGUI()
    app.mainloop()
