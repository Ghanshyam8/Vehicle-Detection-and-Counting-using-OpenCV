from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import os

app = Flask(__name__)
CORS(app)

algo = cv2.bgsegm.createBackgroundSubtractorMOG()

UPLOAD_FOLDER = './uploaded_videos'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400

    video = request.files['video']
    video_path = os.path.join(UPLOAD_FOLDER, video.filename)
    video.save(video_path)

    # Process the video and get vehicle count
    vehicle_count = process_video(video_path)
    return jsonify({'vehicle_count': vehicle_count, 'video_filename': video.filename}), 200

@app.route('/delete', methods=['POST'])
def delete_video():
    data = request.get_json()
    video_filename = data.get('video_filename')

    if not video_filename:
        return jsonify({'error': 'No video filename provided'}), 400

    video_path = os.path.join(UPLOAD_FOLDER, video_filename)

    if os.path.exists(video_path):
        os.remove(video_path)
        return jsonify({'message': 'Video deleted successfully'}), 200
    else:
        return jsonify({'error': 'Video not found'}), 404

def center_handle(x, y, w, h):
    x1 = int(w / 2)
    y1 = int(h / 2)
    cx = x + x1
    cy = y + y1
    return cx, cy


def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Error: Unable to open video file.")

    counter = 0
    next_vehicle_id = 1  # ID counter for vehicles
    tracked_vehicles = {}
    
    offset = 6
    count_line_position = 550
    min_width_react = 80
    min_height_react = 80

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(grey, (3, 3), 5)
        img_sub = algo.apply(blur)

        dilate = cv2.dilate(img_sub, np.ones((5, 5), np.uint8))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilate = cv2.morphologyEx(dilate, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(dilate, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw the counting line on the frame
        cv2.line(frame, (0, count_line_position), (1280, count_line_position), (255, 127, 0), 3)

        new_detections = []

        # Process detected contours (vehicles)
        for (i, c) in enumerate(contours):
            (x, y, w, h) = cv2.boundingRect(c)
            if w >= min_width_react and h >= min_height_react:
                center = (int(x + w / 2), int(y + h / 2))
                new_detections.append(center)
                # Draw the bounding box around detected vehicle
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        updated_tracked_vehicles = {}
        vehicle_id_to_remove = []

        # Match existing vehicles with new detections
        for vehicle_id, (vx, vy, counted) in tracked_vehicles.items():
            closest_detection = None
            min_distance = float("inf")

            for detection in new_detections:
                dx, dy = detection
                distance = ((vx - dx) ** 2 + (vy - dy) ** 2) ** 0.5
                if distance < 50:  # Threshold for matching
                    if distance < min_distance:
                        min_distance = distance
                        closest_detection = detection

            if closest_detection:
                updated_tracked_vehicles[vehicle_id] = (*closest_detection, counted)
                new_detections.remove(closest_detection)
            else:
                vehicle_id_to_remove.append(vehicle_id)
                #updated_tracked_vehicles[vehicle_id] = (vx, vy, counted)

            
        for vehicle_id in vehicle_id_to_remove:
            del tracked_vehicles[vehicle_id]
            
        # Assign IDs to new detections
        for detection in new_detections:
            updated_tracked_vehicles[next_vehicle_id] = (*detection, False)
            next_vehicle_id += 1

        tracked_vehicles = updated_tracked_vehicles

        # Count vehicles crossing the line
        for vehicle_id, (vx, vy, counted) in tracked_vehicles.items():
            if not counted and count_line_position - offset < vy < count_line_position + offset:
                counter += 1
                tracked_vehicles[vehicle_id] = (vx, vy, True)
                cv2.line(frame, (0, count_line_position), (frame.shape[1], count_line_position), (0, 127, 255), 3)

        
        # Display vehicle count
        cv2.putText(frame, "VEHICLE COUNTER: " + str(counter), (450, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)

        # Show the frame
        cv2.imshow('Video Original', frame)
        if cv2.waitKey(1) == 13:  # Press Enter to stop
            break

    cap.release()
    cv2.destroyAllWindows()
    return counter

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
