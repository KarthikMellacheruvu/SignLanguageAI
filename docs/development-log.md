# Development Journal

## December 29, 2026 


### Milestone #1 —  Real-Time Hand Landmark Detection


#### What I Built
So far, I have successfully gotten my webcam to integrate with my PyCharm. And most importantly, I have programmed it so 
the computer can detect my hands, joints; It marks special points on my hand with green dots, and is able to track both 
hands simultaneously. This is thanks to the use of OpenCV, which allows me to do all of these things.


#### What I Learned
I have learned about these new models and technologies that are able to detect my hands in real-time.

Some specific concepts I learned include:

- Using pretrained machine learning models.
- Converting images from BGR to RGB.
- Using nested for loops in Python.


#### Challenges I Encountered
The main challenges I have encountered so far has been the change from Java syntax to Python syntax. I have made countless
mistakes on syntax and order. 

#### How I Solved Them
I used AI-assisted guidance to help me understand Python
syntax, identify errors, and learn unfamiliar programming
concepts.

After using AI-generated starter code for webcam access,
I worked through the coding to implement hand tracking detection.

Comparing Python syntax to Java also helped me understand
concepts I was already familiar with in a different language.

#### What I Want to Improve

I want to improve the camera tracking ability, because so far, the camera works but it flickers, and I want to keep the 
detection as smooth as possible.




### Milestone #2 —  Hand Skeleton Visualization

After successfully detecting 21 individual landmarks on each
hand, I wanted to connect those points to create a skeleton-like
representation of my hands.

I implemented a system that stores the coordinates of each
landmark and draws 21 connections per hand in real time.

#### What I Learned

During this stage, I became more familiar with Python lists,
tuples, indexing, and nested loops.

I learned how to store two coordinates as a single tuple and
append that tuple to a list. I also learned about tuple
unpacking, which allowed me to access two values during
each iteration of a loop.

#### Challenges I Encountered

One of my biggest challenges was understanding where to place
certain lines of code within nested loops.

Initially, I created my list inside the inner loop, which
would have reset the list every time a new landmark was
processed.


#### How I Solved Them

I used AI-assisted guidance to understand how the placement
of code affects the execution of nested loops and to help
implement the landmark connection loop.

I began thinking about how many times each section of my
code should execute. For example, I needed to create one
list per hand, but append coordinates 21 times per hand.

#### What I Want to Improve

My next goal is to distinguish between left and right hands
and display that information directly on the webcam.

I also want to measure the program's performance by calculating
its frames per second.

#### Result

![Hand Skeleton](../assets/screenshots/hand_skeleton.png)

### Milestone #3 —  Debugging Reversed Hand Classification

#### The Problem

While implementing left and right hand identification, I noticed
that whenever I raised my right hand, MediaPipe classified it
as my left hand, and vice versa.

Interestingly, the model was making these incorrect predictions
with high confidence, which made me question whether the issue
was with the model or how I was processing the webcam footage.

#### Investigating the Problem

I suspected that horizontally flipping the webcam image before
passing it into MediaPipe was affecting its predictions.

To test this, I temporarily commented out the following line:

    frame = cv2.flip(frame, 1)

After running the program again, MediaPipe correctly identified
both hands. However, the webcam displayed my right hand on the
left side of the screen, making the experience less intuitive.

#### How I Solved It

Instead of flipping the image before hand detection, I allowed
MediaPipe to analyze the original image and flipped the frame
only when displaying it.

    cv2.imshow("SignLanguageAI", cv2.flip(frame, 1))

#### Testing Results

| Configuration | Correct Hand Labels | Mirrored Display |
|---|---|---|
| Flip before detection | No | Yes |
| No flipping | Yes | No |
| Flip after detection | Yes | Yes |

#### What I Learned

I learned that the order in which image processing operations
are performed can significantly affect a machine learning
model's predictions.

I also learned that a high confidence score does not necessarily
mean a prediction is correct.

---

## December 30, 2026

### Milestone 4 — Real-Time Hand Identification and Labeling

#### What I Built

I implemented a feature that identifies whether a detected
hand is the left or right hand and displays the corresponding
label above it in real time.

The labels also follow the hand wherever it moves.

#### What I Learned

I learned how to use Python's enumerate() function to access
both the index and the element of a list during each iteration.

I also learned how to use OpenCV's putText() function to
display text directly onto video frames.

#### Challenges I Encountered

I mistakenly placed the label calculations inside the connection
loop, which caused the same label to be stored 21 times
per hand instead of once.

#### How I Solved Them

With AI-assisted guidance, I corrected the indentation and
separated the label calculations from the connection loop.

I also drew the text after mirroring the webcam frame so
that the labels would remain readable.

#### What I Want to Improve

My next goal is to measure the application's real-time
performance by implementing a frames per second counter.

I also really want to get better at indentation, as that seems
to be my most common mistake for which I need guidance to fix.

![Hand Identification](../assets/screenshots/hand_labels.png)

---

### Milestone 5 — Real-Time Performance Monitoring

#### What I Built

I implemented an FPS counter to measure how efficiently
my application processes webcam frames in real time.

#### Why I Implemented This Feature

I wanted to implement an FPS counter because as my project
becomes more complex, I need a way to measure how efficiently
my program processes information in real time.

Since sign language involves movement, especially with letters
like J and Z, a low frame rate could cause the program to miss
important finger movements.


#### Performance Testing

I tested my application under three different conditions
and observed the results.

| Condition | Average Observed FPS |
|-----------|----------------------|
| No hands visible | 60 |
| One hand visible | 30 |
| Two hands visible | 30 |

This shows that the webcam is smooth enough to read the hand signs
with the highest delay being around 33 milliseconds at 30 FPS.

---

### Milestone 6 — Code Refactoring and Modular Programming

#### What I Built

I reorganized my program into five separate functions, each
responsible for a different part of the application.

| Function | Responsibility |
|----------|---------------|
| calculate_fps() | Calculate frames per second |
| detect_hands() | Process images and detect hands |
| draw_landmarks() | Draw hand landmarks and connections |
| draw_labels() | Display hand identification labels |
| main() | Control application execution |

#### Why I Implemented This Feature

As my program became more complex, I noticed that keeping
all the code inside one large while loop would make future
development difficult.

I wanted to organize my code before introducing machine
learning so that I could reuse existing functions without
having to rewrite them.

#### What I Learned

I learned how to define functions in Python, pass arguments,
return values, and reuse existing code.

I also learned about variable scope and how the main entry
point allows me to import functions into other Python files
without automatically starting the webcam.

#### Challenges I Encountered

While reorganizing my code, I accidentally duplicated some
variables and function calls. I also had to determine which
variables belonged inside functions and which needed to
remain accessible throughout the program.


---

### Milestone 7 — Performance Benchmarking

#### Why I Conducted This Experiment

I wanted to determine how detecting additional hands
affected the performance of my application before introducing
my own machine learning model.

### Hypothesis

#### Hypothesis

I expected the application's FPS to decrease noticeably
as more hands entered the frame because the program would
need to process additional landmarks and connections.

I was disproved by this as the results show near equal frames per second.

#### How I did it

I recorded the time between consecutive frames using
Python's time module and calculated performance statistics
under three different conditions.

#### Results

| Condition | Average FPS | Average Frame Time |
|-----------|-------------|-------------------|
| No hands | 29.96 | 33.38 ms |
| One hand | 29.88 | 33.47 ms |
| Two hands | 29.78 | 33.58 ms |



#### Observations

I initially estimated that the program was running at
approximately 60 FPS without hands. However, collecting
actual measurements revealed that the average was closer
to 30 FPS.

This experiment was necessary for me to understand how this delay 
could potentially affect the computer's ability to read the hand signs.

---

### Milestone 8 — Feature Extraction and Coordinate Normalization

#### What I Built

I created a separate Python program called collect_data.py
that reuses the hand detection functions from my original
application.

I implemented functions that extract the X, Y, and Z
coordinates from all 21 hand landmarks, producing 63
numerical features for each detected hand.

#### Why I Implemented This Feature

I realized that someone could perform the same sign in
different locations within the webcam frame and produce
completely different coordinates.

I wanted my machine learning model to focus on the shape
of the hand while reducing the influence of its position
and distance from the camera.

#### How It Works

I used the wrist as a reference point and subtracted its
coordinates from every landmark. I then divided each
coordinate by the largest absolute coordinate value
to normalize the scale.

#### Testing and Results

I verified that each detected hand produced 63 numerical
features and that the normalized wrist coordinates were
always (0, 0, 0).

---

### Milestone 9 — Building a Custom Data Collection System

#### What I Built

I implemented a keyboard-controlled data collection system
that allows me to select an ASL letter and capture its
corresponding hand landmark coordinates using the space-bar.

Each sample is saved into a CSV file containing 65 values

#### Testing and Results

I successfully recorded three samples of the ASL letter A
and verified that the coordinate values were stored correctly.

---

### Milestone 10 — Dataset Collection and Validation

#### What I Accomplished

I collected 921 labeled hand samples representing five
ASL letters: A, B, C, L and Y.

Each sample contains 63 normalized coordinate features,
resulting in 58,023 numerical feature values.

#### Data Collection Methodology

I collected samples under five different categories of
conditions:

- Normal hand positioning
- Different hand orientations
- Different distances from the webcam
- Different lighting conditions
- A combination of these variations

I manually inspected landmark placement before capturing
samples to reduce the likelihood of recording inaccurate
hand coordinates.

#### Dataset Validation

With AI-assisted analysis, I evaluated my dataset for
missing values, duplicate samples, invalid coordinates,
and normalization errors.

| Validation Metric | Result |
|-------------------|--------|
| Total samples | 921 |
| Missing values | 0 |
| Exact duplicate samples | 0 |
| Normalization errors | 0 |
| Potential anomalous samples | 1 |

#### Observations

One interesting finding was that a sample labeled Y
contained coordinate patterns similar to samples labeled B.

This made me realize that even manually collected datasets
can contain unusual observations that require investigation.

#### Training and Testing Preparation

I decided to reserve the final mixed-condition recording
session for independent testing.

This leaves 720 samples for model development and 201
samples for final evaluation.

One limitation of my current dataset is that all samples
were collected from a single person. I eventually want
to evaluate how well my model performs on unfamiliar users.

---

## December 31, 2026

### Milestone 11 — Dataset Preparation and Separation

#### What I Built

I created a Python program called prepare_data.py that uses
Pandas to inspect and separate my collected dataset
into development and testing subsets.

#### Why I Implemented This Feature

I wanted to ensure that my machine learning model would
be evaluated using samples it had never encountered
during training.

Because consecutive samples from the same recording session
can be very similar, I decided to separate my dataset by
recording session instead of randomly distributing samples.

#### Results

| Dataset | Samples | Percentage |
|---------|---------|------------|
| Development | 720 | 78.18% |
| Testing | 201 | 21.82% |
| Total | 921 | 100% |

#### Limitations

Since all samples were collected from my own hand, the
results will primarily reflect the model's ability to
recognize my signs under different recording conditions.

I plan to eventually evaluate the model on unfamiliar users.

---

### Milestone 12 — Training My First Machine Learning Model

#### What I Built

I trained my first machine learning classifier using the
K-Nearest Neighbors algorithm to recognize five ASL letters
from normalized hand landmark coordinates.

#### Why I Chose KNN

I wanted to begin with an algorithm that was relatively
straightforward to understand and could establish a baseline
for comparing more complex machine learning models.

KNN classifies unfamiliar samples by identifying similar
examples within the training dataset.

#### Training Methodology

I implemented three-fold stratified group cross-validation
using recording session identifiers to prevent samples from
the same session appearing in both training and validation.

I configured the classifier to use five nearest neighbors.

#### Results

| Fold | Validation Samples | Accuracy |
|------|-------------------|----------|
| 1 | 179 | 99.44% |
| 2 | 361 | 99.72% |
| 3 | 180 | 100.00% |
| Overall | 720 | 99.72% |

The classifier correctly predicted 718 out of 720
validation samples.

#### Observations

Only two samples were incorrectly classified across all
three validation folds. I want to investigate which letters
were confused and what caused these errors.

#### Limitations

Although the initial results were promising, all samples
were collected from my own hand, and the dataset currently
contains only five relatively distinct letters.

I need to test further to determine whether the model
can generalize to unfamiliar users and more complex signs.

#### Next Steps

I plan to compare KNN against Random Forest, Support Vector
Machines, and a neural network to determine which algorithm
provides the best balance of accuracy and efficiency.

---

### Milestone 13 — Comparing Machine Learning Algorithms

#### What I Built

After establishing K-Nearest Neighbors as my baseline model,
I implemented three additional classification algorithms:
Random Forest, Support Vector Machine, and a neural network
using PyTorch.

#### Why I Conducted This Experiment

I wanted to determine whether different machine learning
algorithms could improve recognition accuracy while using
the same hand landmark coordinates.

I was also interested in understanding how a neural network
would perform compared to traditional machine learning
algorithms.

#### Methodology

I evaluated all four classifiers using the same three
cross-validation folds to ensure a consistent comparison.

I separated the samples based on recording sessions to
prevent samples from the same session from appearing in
both training and validation within a fold.

The models used the following configurations:

- KNN with five nearest neighbors.
- Random Forest with 100 decision trees.
- SVM with an RBF kernel and feature standardization.
- Neural network with two hidden layers, ReLU activation
  functions, and 100 training epochs per fold.

#### Neural Network Architecture

I built a neural network using PyTorch consisting of:

- 63 input features representing 21 hand landmarks.
- First hidden layer containing 64 neurons.
- Second hidden layer containing 32 neurons.
- Five output neurons representing A, B, C, L, and Y.
- 6,341 trainable parameters.

I used cross-entropy loss to measure prediction error
and the Adam optimizer to update the network's weights
and biases through backpropagation.

#### Results

| Algorithm | Correct Predictions | Validation Accuracy |
|-----------|---------------------|---------------------|
| Random Forest | 720/720 | 100.00% |
| KNN | 718/720 | 99.72% |
| SVM | 707/720 | 98.19% |
| Neural Network | 700/720 | 97.22% |

#### Neural Network Training Results

| Fold | Loss at Epoch 10 | Loss at Epoch 100 |
|------|------------------|-------------------|
| Fold 1 | 1.3800 | 0.0139 |
| Fold 2 | 1.3865 | 0.0164 |
| Fold 3 | 1.3738 | 0.0212 |

#### Observations

Random Forest achieved the highest validation accuracy,
correctly classifying every validation sample.

One thing I found interesting was that KNN outperformed
both SVM and the neural network despite being a relatively
straightforward algorithm.

Although the neural network's training loss consistently
decreased, it achieved the lowest validation accuracy
of the four models.

The relatively small dataset and the structure of the
hand landmark coordinates may have contributed to these
results.
#### How I did it

For this part, I used AI-assisted guidance to help with 
imports and the four algorithms to validate their
accuracy. This part was very hard, and could not be done
without the use of AI for me, considering that I am still
intermediate with Python and machine algorithms.

---

### Milestone 14 — Classification Error Analysis and Feature Importance

#### Why I Conducted This Experiment

Although I had already evaluated the accuracy of my models,
I wanted to understand which letters they struggled to
recognize and which hand landmarks contributed most to
their predictions.

#### What I Built

I implemented confusion matrices and classification reports
to evaluate precision, recall, and F1 scores across all
four models.

I also extracted feature importance scores from the Random
Forest classifier and averaged them across the three
cross-validation folds.

#### Classification Errors

| Model | Incorrect Predictions |
|-------|----------------------|
| Random Forest | 0 |
| KNN | 2 |
| SVM | 13 |
| Neural Network | 20 |

#### Feature Importance

| Feature | Landmark | Importance |
|---------|----------|------------|
| y20 | Pinky fingertip | 6.20% |
| y8 | Index fingertip | 5.85% |
| y7 | Index finger upper joint | 5.13% |
| y19 | Pinky upper joint | 5.11% |
| y4 | Thumb tip | 4.86% |

#### Observations

One of the most interesting findings was that 33 out of
35 incorrect predictions across the four models involved
the letter Y.

I also discovered that the vertical position of the pinky
fingertip was the highest-ranked feature in Random Forest.

Since the letter Y involves extending the pinky and thumb,
I want to investigate whether variations in finger
positioning contribute to classification errors.

#### What I Learned

I learned that accuracy alone provides limited information
about a model's behavior.

Confusion matrices helped me identify specific classification
errors, while feature importance helped me understand which
coordinates contributed most to the Random Forest's decisions.

---

### Milestone 15 — Final Model Selection and Testing

#### Model Selection

After comparing four machine learning algorithms, I selected
Random Forest as my initial classification model due to its
validation accuracy and relatively low prediction time.

I retrained the classifier using all 720 development samples
before evaluating it on my reserved testing dataset.

#### Why I Reserved a Testing Dataset

I wanted to determine how well my model would perform
on samples that had never been used during training
or model selection.

I reserved an entire recording session containing 201
samples to reduce the risk of data leakage.

#### Final Results

| Metric | Result |
|--------|--------|
| Training Samples | 720 |
| Testing Samples | 201 |
| Validation Accuracy | 100.00% |
| Testing Accuracy | 96.02% |
| Correct Predictions | 193 |
| Incorrect Predictions | 8 |
| Macro F1 Score | 95.96% |

#### Individual Letter Performance

| Letter | Correct Predictions | Recall |
|--------|---------------------|--------|
| A | 40/40 | 100% |
| B | 40/40 | 100% |
| C | 32/40 | 80% |
| L | 40/40 | 100% |
| Y | 41/41 | 100% |

#### Observations

My model achieved 100% validation accuracy but decreased
to 96.02% accuracy when evaluated on the reserved testing
dataset.

I found it particularly interesting that all eight incorrect
predictions occurred when the model classified C as B.

This differed from my earlier cross-validation experiments,
where Y was involved in most classification errors across
the four algorithms.

### Next Steps
I want to save the trained model and integrate it into
my existing webcam application to begin real-time
letter recognition.

---

### Milestone 16 — Real-Time ASL Letter Recognition

#### What I Built

I successfully integrated my trained Random Forest
classifier into a live webcam application.

The program can now recognize five ASL fingerspelling
letters (A, B, C, L, and Y) in real time and display
the predicted letter directly on the webcam feed.

This was the first time I was able to interact with
a machine learning model I trained using my own dataset.

#### How It Works

I created a separate Python file called recognize.py
and reused functions from my previous hand tracking
and data collection programs.

The application performs the following steps for
each captured frame:

1. Detects a hand using MediaPipe.
2. Extracts 63 landmark coordinates.
3. Normalizes the coordinates using the same
   preprocessing method used during training.
4. Passes the coordinates into my trained model.
5. Displays the predicted letter using OpenCV.

#### Challenges I Encountered

During live testing, I noticed that performing the
letter C with my left hand occasionally resulted
in the model predicting B.

After reviewing my dataset, I realized that all
921 samples had been collected using my right hand.

I suspect that differences in hand orientation
may contribute to this issue.

#### What I Learned

I learned how to save and reload a trained machine
learning model using Joblib.

I also learned why consistent preprocessing between
training and real-time prediction is important.

#### Current Limitations

- Recognition is currently limited to five letters.
- The model was trained exclusively on my right hand.
- Unsupported gestures are still classified as one
  of the five known letters.
- Predictions may fluctuate when transitioning
  between signs.

#### Next Steps

I want to implement prediction confidence scores,
improve prediction stability, and support recognition
using either hand.

---

## January 1, 2027

### Milestone 17 — Prediction Confidence and Stabilization

#### What I Built

I implemented a prediction confidence display that shows
how strongly my Random Forest classifier favors a particular
letter.

I also implemented a prediction stabilization system to
reduce temporary classification errors and improve the
consistency of real-time recognition.

#### Why I Implemented This

I noticed that when transitioning between different letters,
the application would occasionally display unintended
predictions for a fraction of a second.

I also wanted to investigate how the model responded to
gestures that it had never been trained to recognize.

#### Prediction Confidence Experiment

I performed each supported letter and several unsupported
gestures using my right hand and recorded the approximate
confidence scores displayed by the application.

| Gesture | Prediction | Confidence |
|---------|------------|------------|
| A | A | 100% |
| B | B | 100% |
| C | C | 100% |
| L | L | 100% |
| Y | Y | 100% |
| Peace Sign | B | 70% |
| Thumbs Up | A | 38% |
| Open Palm | B | 52% |
| OK Sign | B | 28% |

#### Observations

All five supported letters received 100% confidence
during this experiment.

The highest confidence recorded for an unsupported
gesture was 70%, while the average was 47%.

These results led me to consider experimenting with
a minimum confidence threshold of 80% to reject
unrecognized gestures in the future.

Additional testing will be necessary before determining
whether this threshold is reliable.

#### How I Improved Prediction Stability

I implemented a sliding window using Python's deque
and Counter data structures.

The program stores the seven most recent predictions
and determines which letter appears most frequently.

A letter must receive at least four matching predictions
before being displayed.

The prediction history is cleared whenever the hand
leaves the camera frame.

#### Results

During live testing, I noticed a significant improvement
in prediction stability and fewer distracting changes
between letters.

#### What I Learned

I learned how temporal smoothing and majority voting
can improve the consistency of real-time classification.

I also learned that a high confidence score does not
necessarily guarantee a correct prediction.

#### Next Steps

I want to restore simultaneous two-hand tracking,
implement independent predictions for each hand,
and investigate handedness normalization.

---

### Milestone 18 — Dual-Hand Recognition and Handedness Normalization

#### What I Built

I expanded my real-time recognition application to support
both hands simultaneously.

Each hand now has its own:

- Hand skeleton and landmark visualization
- Left or right identification
- Letter prediction
- Confidence score
- Independent prediction history

I also added black backgrounds behind the displayed text
to improve readability under different lighting conditions.

#### Problem I Encountered

While testing dual-hand recognition, I noticed that my
model sometimes produced different predictions when I
performed the same letter with both hands.

For example, when performing the letter C simultaneously
with both hands, the application produced the following
results.

| Hand | Predicted Letter | Confidence |
|------|------------------|------------|
| Left | B | 67% |
| Right | C | 89% |

Although I was performing the same gesture, the model
incorrectly classified my left hand.

![Before Handedness Normalization](../assets/screenshots/handedness_before.png)

#### Investigating the Cause

I remembered that all 921 samples in my original dataset
had been collected using my right hand.

Although I had already normalized landmark coordinates
to account for hand position and size, I had not accounted
for the mirrored geometry between left and right hands.

This meant that the horizontal coordinates of corresponding
landmarks could have opposite signs depending on which
hand was performing the gesture.

#### How I Solved It

With AI-assisted guidance, I implemented handedness
normalization by mathematically reflecting the horizontal
coordinates of left-hand landmarks.

Since my coordinates were already relative to the wrist,
I multiplied each normalized X-coordinate by -1 while
preserving the Y and Z coordinates.

I used this code:

##### Convert left-hand coordinates to right-hand orientation
    if handedness == "Left":
        for j in range(0, len(normalized_features), 3):
            normalized_features[j] *= -1

This transformed the left-hand coordinates into an
orientation more consistent with my right-hand
training data.

The transformation was applied only to the numerical
features passed into the classifier, leaving the webcam
display unchanged.
#### Results

After implementing handedness normalization, I repeated
the experiment and observed that the application correctly
recognized C using both hands simultaneously.

I was able to address this particular classification
issue without collecting additional training samples
or retraining my model.

![After Handedness Normalization](../assets/screenshots/handedness_after.png)

#### What I Learned

I learned how mathematical transformations can be used
to improve the consistency of machine learning inputs.

This experience also helped me understand the importance
of considering how training data is collected and how
differences between training and real-world conditions
can affect model performance.

---

### Milestone 19 — Confidence-Based Gesture Rejection

#### What I Built

I implemented a confidence threshold to reduce incorrect
predictions when performing unsupported hand gestures.

When the model's confidence falls below the specified
threshold, the application displays "Unknown" in red.

#### Challenges I Encountered

I initially implemented an 80% confidence threshold based
on my earlier confidence experiments.

However, I noticed that correctly performed letters were
sometimes rejected when my hand was positioned at a
slightly different angle.

I also discovered that majority voting could override
the confidence threshold using previous predictions.

#### How I Solved Them

I adjusted the prediction logic to enforce the confidence
threshold before and after majority voting.

I also experimented with lowering the threshold from
80% to 74% to accommodate natural variations in hand
positioning.

#### Limitations I Discovered

While testing unsupported gestures, I held up four
spread fingers with my thumb tucked in.

Despite this gesture differing from the ASL letter B,
the model classified it as B with 98% confidence.

This demonstrated that confidence-based rejection alone
cannot reliably distinguish every unsupported gesture.

#### What I Learned

I learned about the trade-off between rejecting valid
gestures and accepting incorrect predictions.

I also learned that a classifier can produce an
incorrect prediction with high confidence.

#### Next Steps

I plan to revisit gesture rejection as I expand my
training dataset and introduce additional letters.

