import streamlit as st
import cv2
import face_recognition
import numpy as np
import pickle
import os
from sklearn.neighbors import KNeighborsClassifier
from datetime import datetime
import pandas as pd


USERS_FILE = "users.pkl"
FACES_DATA_FILE = "facesdata.pkl"
ATTENDANCE_LOGS_DIR = "attendancelogs"


if os.path.exists(USERS_FILE):
    with open(USERS_FILE, "rb") as f:
        users = pickle.load(f)
else:
    users = {}


if os.path.exists(FACES_DATA_FILE):
    with open(FACES_DATA_FILE, "rb") as f:
        faces_data, names = pickle.load(f)
else:
    faces_data, names = [], []


if not os.path.exists(ATTENDANCE_LOGS_DIR):
    os.makedirs(ATTENDANCE_LOGS_DIR)


def save_users():
    with open(USERS_FILE, "wb") as f:
        pickle.dump(users, f)


def save_faces_data():
    with open(FACES_DATA_FILE, "wb") as f:
        pickle.dump((faces_data, names), f)


def create_user(username, password):
    if username in users:
        return False
    users[username] = password
    save_users()
    return True


def check_user(username, password):
    return username in users and users[username] == password


def add_face_encoding(username):
    cap = cv2.VideoCapture(0)
    count = 0
    stframe = st.empty()
    while count < 25:   # limit face captures to 25
        ret, frame = cap.read()
        if not ret:
            break
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb_frame)
        encodings = face_recognition.face_encodings(rgb_frame, boxes)
        for encoding in encodings:
            faces_data.append(encoding)
            names.append(username)
            count += 1
        stframe.image(rgb_frame, channels="RGB")
    cap.release()
    save_faces_data()
    st.success("Faces registered successfully!")


def run_attendance(username):
    if not faces_data:
        st.error("No faces registered yet!")
        return
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(faces_data, names)


    attendance_file = f"{ATTENDANCE_LOGS_DIR}/{username}_attendance.csv"
    if not os.path.exists(attendance_file):
        pd.DataFrame(columns=["Name", "Time"]).to_csv(attendance_file, index=False)


    stframe = st.empty()


    # Initialize stop flag
    if "stop_attendance" not in st.session_state:
        st.session_state.stop_attendance = False


    # Create Stop button once
    if st.button("Stop Attendance", key="stop_attendance_button"):
        st.session_state.stop_attendance = True


    cap = cv2.VideoCapture(0)
    while not st.session_state.stop_attendance:
        ret, frame = cap.read()
        if not ret:
            break
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb_frame)
        encodings = face_recognition.face_encodings(rgb_frame, boxes)


        for encoding, (top, right, bottom, left) in zip(encodings, boxes):
            name = knn.predict([encoding])[0]
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)


            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            df = pd.read_csv(attendance_file)
            # Log only if not logged today for this name
            if not ((df["Name"] == name) & (df["Time"].str.contains(now[:10]))).any():
                new_row = pd.DataFrame([[name, now]], columns=["Name", "Time"])
                df = pd.concat([df, new_row], ignore_index=True)
                df.to_csv(attendance_file, index=False)


        stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    cap.release()
    st.session_state.stop_attendance = False  # reset for next use


def view_logs(username):
    attendance_file = f"{ATTENDANCE_LOGS_DIR}/{username}_attendance.csv"
    if not os.path.exists(attendance_file):
        st.warning("No attendance logs found.")
        return
    df = pd.read_csv(attendance_file)
    st.dataframe(df)


# Streamlit UI
st.title("Face Detection Attendance System with Streamlit")
menu = ["Login", "Register"]
choice = st.sidebar.selectbox("Menu", menu)


if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""


if choice == "Register":
    st.subheader("Create New Account")
    new_user = st.text_input("Username")
    new_pass = st.text_input("Password", type="password")
    if st.button("Register"):
        if create_user(new_user, new_pass):
            st.success("User created successfully! Please login.")
        else:
            st.error("Username already exists.")
elif choice == "Login":
    st.subheader("Login")
    user = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if check_user(user, password):
            st.session_state.logged_in = True
            st.session_state.username = user
            st.success(f"Logged in as {user}")
        else:
            st.error("Invalid username or password.")


if st.session_state.logged_in:
    st.sidebar.subheader(f"Welcome, {st.session_state.username}")
    app_mode = st.sidebar.selectbox("Choose Action",
                                    ["Dashboard", "Add Faces", "Start Attendance", "View Logs", "Logout"])
    if app_mode == "Dashboard":
        st.write(f"Hello, {st.session_state.username}! Use the sidebar to navigate.")
    elif app_mode == "Add Faces":
        st.subheader("Register Your Face")
        if st.button("Start Face Registration"):
            add_face_encoding(st.session_state.username)
    elif app_mode == "Start Attendance":
        st.subheader("Face Attendance")
        run_attendance(st.session_state.username)
    elif app_mode == "View Logs":
        st.subheader("Attendance Logs")
        view_logs(st.session_state.username)
    elif app_mode == "Logout":
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.success("Logged out.")
