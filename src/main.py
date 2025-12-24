import cv2
import tkinter as tk
from tkinter import filedialog, ttk
from helper import thresholding, segmentation, cnn
from PIL import Image, ImageTk
        
class OutputGUI:
    def __init__(self, original_image, final_image, char_list, prediction):
        self.root = tk.Tk()
        self.root.title("OCR Results")
        self.root.geometry("1000x500")  

        # Weights for equal distribution
        self.root.grid_rowconfigure(0, weight=1) # Row 1: Images
        self.root.grid_rowconfigure(1, weight=1) # Row 2: Segments
        self.root.grid_rowconfigure(2, weight=1) # Row 3: Prediction
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        # Row 1: Original and Binarized Images 
        self.orig_frame = tk.LabelFrame(self.root, text="Original Image")
        self.orig_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        
        self.bin_frame = tk.LabelFrame(self.root, text="Binarized Image")
        self.bin_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)

        # Helper to display OpenCV images in Labels
        self.display_image(original_image, self.orig_frame, is_color=True)
        self.display_image(final_image, self.bin_frame, is_color=False)

        # Row 2: Segmented Characters (Scrollable)
        self.seg_frame = tk.LabelFrame(self.root, text="Segmented Characters")
        self.seg_frame.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)

        self.canvas = tk.Canvas(self.seg_frame)
        self.scrollbar = ttk.Scrollbar(self.seg_frame, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        # Add characters to grid 
        self.char_tk_images = []
        for i, char_img in enumerate(char_list):
            char_pil = Image.fromarray(char_img).resize((28, 28), Image.NEAREST)
            char_tk = ImageTk.PhotoImage(char_pil)
            self.char_tk_images.append(char_tk)
            
            lbl = tk.Label(self.scrollable_frame, image=char_tk, bd=1, relief="solid")
            lbl.grid(row=i // 20, column=i % 20, padx=5, pady=5)

        # Row 3: Predicted Text 
        self.text_frame = tk.LabelFrame(self.root, text="Predicted Text Output")
        self.text_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=5, pady=2)
        
        self.pred_text_box = tk.Text(self.text_frame, font=("Courier", 12), height=5, wrap="word")
        self.pred_scroll = ttk.Scrollbar(self.text_frame, orient="vertical", command=self.pred_text_box.yview)
        self.pred_text_box.configure(yscrollcommand=self.pred_scroll.set)

        self.pred_scroll.pack(side="right", fill="y")
        self.pred_text_box.pack(side="left", fill="both", expand=True)
        
        # Insert prediction and disable editing
        self.pred_text_box.insert(tk.END, prediction)
        self.pred_text_box.config(state=tk.DISABLED)
        
    def display_image(self, cv_img, parent_frame, is_color=True):
        if is_color:
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        else:
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
        
        pil_img = Image.fromarray(cv_img)
        pil_img.thumbnail((450, 250)) 
        tk_img = ImageTk.PhotoImage(pil_img)
        
        if not hasattr(self, 'img_refs'): self.img_refs = []
        self.img_refs.append(tk_img)
        
        lbl = tk.Label(parent_frame, image=tk_img)
        lbl.pack(expand=True, fill="both")

    def run(self):
        self.root.mainloop()

def select_model():
    root = tk.Tk()
    root.withdraw() 
    
    root.attributes('-topmost', True)
    root.lift()                      
    root.focus_force()
    
    file_path = filedialog.askopenfilename(
        # initialdir="/", 
        title="Select a model", 
        filetypes=[("Model files", "*.h5 *.keras")]
    )

    root.destroy()
    
    return file_path
    
def select_image():
    root = tk.Tk()
    root.withdraw() 
    
    root.attributes('-topmost', True)
    root.lift()                      
    root.focus_force()
    
    file_path = filedialog.askopenfilename(
        # initialdir="/", 
        title="Select an image", 
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )

    root.destroy()
    
    return file_path

def main_func():
    isLoad = input("Load model?[Y/N] ")
    
    if (isLoad.upper() == "Y"):
        model_path = select_model()
        if model_path:
            model = cnn.load_cnn_model(model_path)
            
        if not model_path or not model:
            model = cnn.train_emnist_model()
    else:
        model = cnn.train_emnist_model()
    
    path = select_image()
    
    if not path:
        print("No file selected...")
        return
    
    # Load as grayscale directly
    original_img = cv2.imread(path)
    if original_img is None:
        print("Error: Could not decode image.")
        return 

    # Process
    final_image = thresholding.binarize_image(original_img)
    
    chars = segmentation.segment_characters(final_image)
    
    text = cnn.predict_text(final_image, model)
    
    app = OutputGUI(original_img, final_image, chars, text)
    app.run()
        
if __name__ == "__main__":
    main_func()