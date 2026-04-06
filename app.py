from flask import Flask, render_template, request, redirect, session
import sqlite3
from datetime import datetime
import pandas as pd
import joblib
from tensorflow import keras

# ================= LOAD MODEL =================
model = keras.models.load_model("stroke_prediction_model.keras", compile=False)
scaler = joblib.load("models/scaler.pkl")
encoders = joblib.load("models/encoders.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")
bmi_mean = joblib.load("models/bmi_mean.pkl")

# ================= APP =================
app = Flask(__name__)
app.secret_key = "secret123"

# ================= DATABASE =================
def init_db():
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT UNIQUE,
        password TEXT,
        age INTEGER
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        email TEXT,
        name TEXT,
        probability REAL,
        result TEXT,
        date TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()

def normalize_form_values(gender, married, work, residence, smoking):
    gender = str(gender).strip()
    married = str(married).strip()
    work = str(work).strip()
    residence = str(residence).strip()
    smoking = str(smoking).strip()

    gender_map = {
        "male": "Male",
        "female": "Female",
        "other": "Other"
    }

    married_map = {
        "yes": "Yes",
        "no": "No"
    }

    work_map = {
        "govt job": "Govt_job",
        "govt_job": "Govt_job",
        "private": "Private",
        "self employed": "Self-employed",
        "self-employed": "Self-employed",
        "children": "children",
        "never worked": "Never_worked",
        "never_worked": "Never_worked"
    }

    residence_map = {
        "urban": "Urban",
        "rural": "Rural"
    }

    smoking_map = {
        "formerly smoked": "formerly smoked",
        "never smoked": "never smoked",
        "smokes": "smokes",
        "unknown": "Unknown"
    }

    gender = gender_map.get(gender.lower(), gender)
    married = married_map.get(married.lower(), married)
    work = work_map.get(work.lower(), work)
    residence = residence_map.get(residence.lower(), residence)
    smoking = smoking_map.get(smoking.lower(), smoking)

    return gender, married, work, residence, smoking

def add_features_from_input(row: pd.DataFrame) -> pd.DataFrame:
    data = row.copy()

    data["age_group"] = pd.cut(
        data["age"],
        bins=[0, 30, 50, 70, 120],
        labels=[0, 1, 2, 3],
        include_lowest=True
    ).astype(int)

    data["high_glucose"] = (data["avg_glucose_level"] >= 140).astype(int)
    data["high_bmi"] = (data["bmi"] >= 30).astype(int)

    data["risk_score"] = (
        data["hypertension"].astype(int)
        + data["heart_disease"].astype(int)
        + (data["avg_glucose_level"] >= 140).astype(int)
        + (data["bmi"] >= 30).astype(int)
        + (data["age"] >= 50).astype(int)
    )
    data["lifestyle_risk"] = (
        (data["avg_glucose_level"] >= 140).astype(int) +
        (data["bmi"] >= 30).astype(int) +
        (data["smoking_status"] == "smokes").astype(int)
)

    return data

def encode_column(col_name, value):
    le = encoders[col_name]
    value = str(value)

    if value not in le.classes_:
        value = le.classes_[0]

    return int(le.transform([value])[0])

# ================= ROUTES =================
@app.route("/")
def home():
    return render_template("login.html")

@app.route("/login", methods=["POST"])
def login():
    email = request.form["email"]
    password = request.form["password"]

    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE email=? AND password=?", (email, password))
    user = cursor.fetchone()
    conn.close()

    if user:
        session["user"] = email
        return redirect("/dashboard")
    return "Invalid Email or Password"

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]

        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()

        try:
            cursor.execute(
                "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
                (name, email, password)
            )
            conn.commit()
            conn.close()
            session["user"] = email
            return redirect("/profile")
        except:
            conn.close()
            return "User already exists"

    return render_template("signup.html")

@app.route("/profile", methods=["GET", "POST"])
def profile():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        name = request.form["name"]
        age = request.form["age"]

        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE users SET name=?, age=? WHERE email=?",
            (name, age, session["user"])
        )
        conn.commit()
        conn.close()

        return redirect("/dashboard")

    return render_template("profile.html")

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")

    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()

    cursor.execute("SELECT name, age FROM users WHERE email=?", (session["user"],))
    user = cursor.fetchone()

    cursor.execute("SELECT COUNT(*) FROM history WHERE email=?", (session["user"],))
    count = cursor.fetchone()[0]

    cursor.execute("""
        SELECT date, probability
        FROM history
        WHERE email=?
        ORDER BY date
    """, (session["user"],))
    history = cursor.fetchall()

    dates = [row[0] for row in history]
    probs = [row[1] for row in history]

    conn.close()

    return render_template(
        "dashboard.html",
        name=user[0],
        age=user[1],
        count=count,
        dates=dates,
        probs=probs
    )

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        return redirect("/")

    prob = None
    result = None
    color = None
    name = None

    if request.method == "POST":
        try:
            name = request.form.get("name", "").strip()

            gender = request.form.get("gender", "").strip()
            age = float(request.form.get("age"))
            hypertension = int(request.form.get("hypertension"))
            heart_disease = int(request.form.get("heart_disease"))
            married = request.form.get("married", "").strip()
            work = request.form.get("work", "").strip()
            residence = request.form.get("residence", "").strip()
            avg_glucose_level = float(request.form.get("glucose"))
            bmi_raw = request.form.get("bmi", "").strip()
            smoking = request.form.get("smoking", "").strip()

            bmi = bmi_mean if bmi_raw in ["", "N/A", None] else float(bmi_raw)

            gender, married, work, residence, smoking = normalize_form_values(
                gender, married, work, residence, smoking
            )

            raw_df = pd.DataFrame([{
                "gender": gender,
                "age": age,
                "hypertension": hypertension,
                "heart_disease": heart_disease,
                "ever_married": married,
                "work_type": work,
                "Residence_type": residence,
                "avg_glucose_level": avg_glucose_level,
                "bmi": bmi,
                "smoking_status": smoking
            }])

            raw_df = add_features_from_input(raw_df)

            raw_df["gender"] = encode_column("gender", raw_df.at[0, "gender"])
            raw_df["ever_married"] = encode_column("ever_married", raw_df.at[0, "ever_married"])
            raw_df["work_type"] = encode_column("work_type", raw_df.at[0, "work_type"])
            raw_df["Residence_type"] = encode_column("Residence_type", raw_df.at[0, "Residence_type"])
            raw_df["smoking_status"] = encode_column("smoking_status", raw_df.at[0, "smoking_status"])

            input_df = raw_df.reindex(columns=feature_columns, fill_value=0)
            input_df = input_df.astype(float)

            input_scaled = scaler.transform(input_df)

            prediction = model.predict(input_scaled, verbose=0)

            if prediction is None or len(prediction) == 0:
                return "Prediction Error"
            
            raw_prob = float(prediction[0][0])
            # Get risk_score from input
            risk_score = input_df["risk_score"].values[0]
            if age > 30:
                base_prob = 0.10   # 10% minimum for adult
            else:
                base_prob = 0.01

            # Boost probability based on risk_score
            rule_prob = risk_score * 0.15   # 0 to ~0.6

            # Combine both
            final_prob = max(raw_prob, rule_prob)

            # Clip final probability
            final_prob = max(0.01, min(final_prob, 0.95))

            prob = round(final_prob * 100, 2)

            if final_prob < 0.1:
                result = "Very Low Risk"
                color = "green"
            elif final_prob < 0.3:
                result = "Low Risk"
                color = "lightgreen"
            elif final_prob < 0.6:
                result = "Moderate Risk"
                color = "orange"
            else:
                result = "High Risk"
                color = "red"
           

            conn = sqlite3.connect("users.db")
            cursor = conn.cursor()
            current_time = datetime.now().strftime("%d-%m-%Y %H:%M")

            cursor.execute("""
                INSERT INTO history (email, name, probability, result, date)
                VALUES (?, ?, ?, ?, ?)
            """, (session["user"], name, prob, result, current_time))

            conn.commit()
            conn.close()

            print("INPUT DF:\n", input_df)
            print("RAW PROB:", raw_prob)

        except Exception as e:
            return f"Error: {str(e)}"

    return render_template(
        "predict.html",
        prob=prob,
        result=result,
        color=color,
        name=name
    )

@app.route("/history")
def history():
    if "user" not in session:
        return redirect("/")

    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, name, probability, result, date
        FROM history
        WHERE email=?
        ORDER BY id DESC
    """, (session["user"],))

    data = cursor.fetchall()
    conn.close()

    return render_template("history.html", data=data)

@app.route("/about")
def about():
    if "user" not in session:
        return redirect("/")
    return render_template("about.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)
app.run(host="0.0.0.0", port=10000)