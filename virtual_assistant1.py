import pandas as pd
import pyttsx3
import tkinter as tk
import threading
import time
import random
from PIL import Image, ImageTk
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# === Load Predictions ===
csv_path = 'segment_predictions.csv'
df = pd.read_csv(csv_path)

# === Voice Engine ===
engine = pyttsx3.init()
engine.setProperty('rate', 160)

# === Relaxation Tips ===
relaxation_tips = [
    "Take a deep breath and hold it for 4 seconds.",
    "Slowly inhale through your nose... exhale through your mouth.",
    "Close your eyes and imagine waves on a calm beach.",
    "Relax your shoulders... unclench your jaw.",
    "Picture a peaceful forest... just you and the wind."
]

# === LLM Setup ===
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")
chat_history_ids = None

# === Chatbot Logic ===
def ask_bot(user_input):
    global chat_history_ids
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors='pt')

    # If there's a long history, trim or reset
    if chat_history_ids is not None and chat_history_ids.shape[-1] > 100:
        chat_history_ids = None

    bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1) if chat_history_ids is not None else new_input_ids
    chat_history_ids = model.generate(bot_input_ids, max_length=1000, pad_token_id=tokenizer.eos_token_id,
                                      no_repeat_ngram_size=2, do_sample=True, top_k=50, top_p=0.95,
                                      temperature=0.8)

    response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)

    # If the model repeats too much, force history reset
    if response.strip() in ["I'm not a good joke.", "I'm not sure."]:
        chat_history_ids = None

    return response


# === Breathing Animation ===
def start_breathing_animation(canvas, circle):
    radius = 25
    grow = True

    def animate():
        nonlocal radius, grow
        r = 3 if grow else -3
        radius += r
        canvas.coords(circle, 150 - radius, 150 - radius, 150 + radius, 150 + radius)

        if radius >= 80:
            grow = False
        elif radius <= 25:
            grow = True

        # Schedule next animation step
        canvas.after(100, animate)

    animate()  # Start animation


# === Virtual Assistant ===
def trigger_virtual_assistant():
    for _, row in df.iterrows():
        if row['predicted_label'] == 1:
            tip = random.choice(relaxation_tips)

            # Voice
            engine.say("You seem stressed. Here's a calming tip.")
            engine.say(tip)
            engine.runAndWait()

            # Main window
            root = tk.Tk()
            root.title("🧘 Virtual Assistant + Chatbot")
            root.geometry("520x600")
            root.configure(bg="#EAF6F6")

            # === Scrollable frame ===
            main_canvas = tk.Canvas(root, bg="#EAF6F6", highlightthickness=0)
            scrollbar = tk.Scrollbar(root, orient="vertical", command=main_canvas.yview)
            scrollable_frame = tk.Frame(main_canvas, bg="#EAF6F6")

            scrollable_frame.bind(
                "<Configure>",
                lambda e: main_canvas.configure(
                    scrollregion=main_canvas.bbox("all")
                )
            )

            window = main_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")

            main_canvas.configure(yscrollcommand=scrollbar.set)
            main_canvas.pack(side="left", fill="both", expand=True)
            scrollbar.pack(side="right", fill="y")

            # === UI Layout ===

            # Title
            tk.Label(scrollable_frame, text="🌿 Virtual Assistant 🌿", font=("Segoe UI", 22, "bold"),
                     bg="#EAF6F6", fg="#37474F").pack(pady=10)

            # Image
            try:
                img = Image.open("relax.jpeg")
                img = img.resize((150, 150))
                img = ImageTk.PhotoImage(img)
                img_label = tk.Label(scrollable_frame, image=img, bg="#EAF6F6")
                img_label.image = img
                img_label.pack(pady=10)
            except:
                print("Image not found!")

            # Tip
            tk.Label(scrollable_frame, text="💡 Tip to Relax:", font=("Segoe UI", 14, "bold"),
                     bg="#EAF6F6", fg="#2C3E50").pack()
            tk.Label(scrollable_frame, text=tip, font=("Segoe UI", 12),
                     bg="#EAF6F6", fg="#555", wraplength=480, justify="center").pack(pady=5)

            # Animation Canvas
            canvas = tk.Canvas(scrollable_frame, width=300, height=200, bg="#EAF6F6", highlightthickness=0)
            canvas.pack(pady=10)
            circle = canvas.create_oval(125, 125, 175, 175, fill="#B2EBF2", outline="")
            start_breathing_animation(canvas, circle)

            # Chat Display
            chat_frame = tk.Frame(scrollable_frame, bg="#EAF6F6")
            chat_frame.pack(pady=10)

            chat_scrollbar = tk.Scrollbar(chat_frame)
            chat_display = tk.Text(chat_frame, height=8, width=62, bg="#FDFDCE", font=("Segoe UI", 10),
                                   yscrollcommand=chat_scrollbar.set, wrap="word")
            chat_scrollbar.config(command=chat_display.yview)
            chat_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            chat_display.pack(side=tk.LEFT, fill=tk.BOTH)

            chat_display.insert(tk.END, "🤖: Hello! I'm here to help. How do you feel?\n")
            chat_display.configure(state='disabled')

            # Chat Entry
            user_input = tk.Entry(scrollable_frame, font=("Segoe UI", 12), width=58, bg="#FFFFFF")
            user_input.pack(pady=5)

            def handle_chat(event=None):
                input_text = user_input.get()
                if input_text.strip():
                    chat_display.configure(state='normal')
                    chat_display.insert(tk.END, f"🧑‍💻: {input_text}\n")
                    user_input.delete(0, tk.END)
                    response = ask_bot(input_text)
                    chat_display.insert(tk.END, f"🤖: {response}\n")
                    chat_display.configure(state='disabled')
                    chat_display.see(tk.END)

            user_input.bind("<Return>", handle_chat)

            # Close Button
            tk.Button(scrollable_frame, text="Feeling Better 😊", font=("Segoe UI", 12),
                      command=root.destroy, bg="#81C784", fg="white", padx=10, pady=5).pack(pady=20)

            user_input.focus()
            root.attributes('-topmost', True)
            root.mainloop()
            break

# === Launch Assistant ===
trigger_virtual_assistant()