import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import tkinter as tk
from tkinter import ttk

# Load dataset
data = pd.read_csv("canteen_crowd.csv")

# Encode features and target
encoders = {}
for col in data.columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

X = data.drop("Crowd", axis=1)
y = data["Crowd"]

# Train model
model = DecisionTreeClassifier(max_depth=3)
model.fit(X, y)

crowd_map = {0: "Low", 1: "Medium", 2: "High"}

# ---------- GUI ----------
root = tk.Tk()
root.title("Canteen Crowd Prediction")
root.geometry("400x450")

def predict_crowd():
    # Read user inputs
    sample = pd.DataFrame([{
        "Day": day_cb.get(),
        "TimeSlot": time_cb.get(),
        "MenuType": menu_cb.get(),
        "FoodPopularity": pop_cb.get(),
        "ExamWeek": exam_cb.get(),
        "Weather": weather_cb.get()
    }])
    
    # Encode input
    for col in sample.columns:
        sample[col] = encoders[col].transform(sample[col])
    
    # Predict
    result = model.predict(sample)
    result_label.config(text="Predicted Crowd: " + crowd_map[result[0]])

# Dropdown fields
fields = [
    ("Day", ["Mon","Tue","Wed","Thu","Fri"]),
    ("Time Slot", ["Morning","Lunch","Evening"]),
    ("Menu Type", ["Normal","Special","Festival"]),
    ("Food Popularity", ["Low","Medium","High"]),
    ("Exam Week", ["Yes","No"]),
    ("Weather", ["Sunny","Cloudy","Rainy"])
]

combos = []

for label, values in fields:
    tk.Label(root, text=label).pack()
    cb = ttk.Combobox(root, values=values, state="readonly")
    cb.current(0)
    cb.pack(pady=3)
    combos.append(cb)

day_cb, time_cb, menu_cb, pop_cb, exam_cb, weather_cb = combos

# Predict button
tk.Button(root, text="Predict Crowd", command=predict_crowd).pack(pady=20)

# Result label
result_label = tk.Label(root, text="", font=("Arial", 16))
result_label.pack(pady=10)

root.mainloop()
