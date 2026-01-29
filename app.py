from flask import Flask, render_template, request, redirect
import os

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["username"]
        os.system(f'python register_face.py "{name}"')
    return redirect("/")

@app.route("/attendance")
def attendance():
    if os.path.exists("attendance_status.txt"):
        os.remove("attendance_status.txt")

    os.system("python recognize_attendance.py")

    if os.path.exists("attendance_status.txt"):
        return redirect("/?status=success")

    return redirect("/")

if __name__ == "__main__":
    app.run(debug=True)
