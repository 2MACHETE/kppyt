import tkinter as tk

from gui import EmotionApp


def main():
    root = tk.Tk()
    EmotionApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()