# SignLanguageAI

I started this project because I wanted to explore how computers,
and more specifically artificial intelligence, can interpret human
movements and understand what people are communicating.

This curiosity led me to explore whether I could build and train
my own AI model to recognize sign language.

I wanted to build something that would challenge my programming
abilities while exploring a real-world accessibility problem.
I was also curious about what happens behind the scenes when
an AI model learns to recognize something and whether I could
train one myself.

## What I'm Building

SignLanguageAI is a computer vision and machine learning project
that aims to recognize American Sign Language (ASL) signs
through a webcam and convert them into readable text and
eventually speech.

I'm starting with individual hand signs and plan to gradually
explore more complex movements as I improve the system.

## Live Recognition Demo

I trained a Random Forest classifier using hand landmark
coordinates collected through my webcam.

The current prototype recognizes five ASL fingerspelling
letters (A, B, C, L, and Y) in real time.

The model achieved 96.02% accuracy on 201 held-out samples
from a separate recording session.

The current version was trained using my right hand.

The following demonstration shows my trained Random Forest
classifier recognizing five ASL letters in real time using
a webcam, MediaPipe, and OpenCV.



https://github.com/user-attachments/assets/d57b5c27-38e3-4c7a-95de-17601fcd1d2f




### Real-Time Hand Landmark Detection

I have implemented real-time hand detection using MediaPipe
and OpenCV. The program can detect two hands simultaneously
and visualize 21 landmarks per hand.

![Hand Detection](assets/screenshots/hand_detection.png)

### Hand Skeleton Visualization

After successfully detecting individual hand landmarks, I wanted
to create a more complete visual representation of the hand.

I used lists and tuples to store coordinate pairs and define
connections between landmarks. Instead of manually writing
21 separate drawing commands, I used a loop to iterate through
each connection and draw the corresponding line.

![Hand Skeleton](assets/screenshots/hand_skeleton.png)

### Real-Time Hand Identification


The application can now distinguish between left and right
hands simultaneously and display dynamic labels that follow
each hand's position.

![Hand Identification](assets/screenshots/hand_labels.png)


### Development Checklist

- [x] Real-time webcam capture
- [x] Hand detection
- [x] Two-hand detection
- [x] Landmark coordinate extraction
- [x] Landmark visualization
- [x] Hand skeleton visualization
- [X] Training dataset collection
- [X] Machine learning classification
- [X] Real-time ASL recognition
- [x] Simultaneous dual-hand recognition
- [x] Handedness normalization
- [x] Independent prediction stabilization for each hand
- [x] Confidence-based gesture rejection

## How can it be used?

One potential application of this project is helping students
practice ASL independently by providing real-time feedback
on the signs they perform.

I also want to explore how this technology could be incorporated
into classrooms as an interactive learning tool for students
who are beginning to learn ASL.

## My Initiative and Ambition

I have taken Java courses and I am intermediate when it comes to Java coding, but I wanted to
challenge myself and do this project in Python. I do have limited experience when it comes to 
Python and machine learning.


## Technologies I Am Using

| Technology | Purpose |
|------------|---------|
| Python | Primary programming language |
| OpenCV | Webcam processing and visualization |
| MediaPipe | Hand detection and landmark extraction |
| NumPy | Numerical operations and data processing |
| Pandas | Dataset organization and preprocessing |
| Scikit-learn | Machine learning and model evaluation |
| PyTorch | Neural network development and training |
| Joblib | Model serialization and loading |
| Git and GitHub | Version control and documentation |



## Measuring Success

I want to evaluate this project based on more than whether
it works on my own computer. My goal is to understand how
reliable the system is under different real-world conditions.

I plan to evaluate the system using the following metrics:

- Recognition accuracy across different signs
- Prediction speed and latency
- Performance under different lighting conditions
- Accuracy when tested by unfamiliar users
- Performance across different camera angles


## Limitations

ASL is a complete language that involves facial expressions,
body movements, spatial positioning, and its own grammar.

The initial version of this project will focus on recognizing
a limited set of isolated signs with only my right hand. In the future, I want to explore dynamic sign recognition,
facial expressions, and the challenges involved in translating
continuous ASL into English.

I have since implemented handedness normalization to
support recognition using either hand. However, further
testing with unfamiliar users and different hand
orientations is necessary.

## Development Journal

Throughout this project, I'll document the challenges I face,
the approaches I experiment with, and the reasoning behind
my technical decisions.

I also want to keep track of what doesn't work, since
understanding why an approach fails is something I consider
an important part of learning computer science.

[View my development journal](docs/development-log.md)


## Learning Resources and AI Assistance

I'm using technical documentation, online learning resources,
and AI-assisted guidance to learn unfamiliar concepts,
troubleshoot errors, and develop this project.

My goal is to understand the code I implement, experiment
with different solutions, and develop the skills to build
similar systems independently.

## Author

Karthik Mellacheruvu
