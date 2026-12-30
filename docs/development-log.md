# Development Journal

## December 29, 2026 — Real-Time Hand Landmark Detection

### What I Built

So far, I have successfully gotten my webcam to integrate with my PyCharm. And most importantly, I have programmed it so 
the computer can detect my hands, joints; It marks special points on my hand with green dots, and is able to track both 
hands simultaneously. This is thanks to the use of OpenCV, which allows me to do all of these things.


### What I Learned
I have learned about these new models and technologies that are able to detect my hands in real-time.

Some specific concepts I learned include:

- Using pretrained machine learning models.
- Converting images from BGR to RGB.
- Using nested for loops in Python.


### Challenges I Encountered
The main challenges I have encountered so far has been the change from Java syntax to Python syntax. I have made countless
mistakes on syntax and order. 

### How I Solved Them
I used AI-assisted guidance to help me understand Python
syntax, identify errors, and learn unfamiliar programming
concepts.

After using AI-generated starter code for webcam access,
I worked through the coding to implement hand tracking detection.

Comparing Python syntax to Java also helped me understand
concepts I was already familiar with in a different language.

### What I Want to Improve

I want to improve the camera tracking ability, because so far, the camera works but it flickers, and I want to keep the 
detection as smooth as possible.


## December 29, 2026 — Hand Skeleton Visualization

### What I Built

After successfully detecting 21 individual landmarks on each
hand, I wanted to connect those points to create a skeleton-like
representation of my hands.

I implemented a system that stores the coordinates of each
landmark and draws 21 connections per hand in real time.

### What I Learned

During this stage, I became more familiar with Python lists,
tuples, indexing, and nested loops.

I learned how to store two coordinates as a single tuple and
append that tuple to a list. I also learned about tuple
unpacking, which allowed me to access two values during
each iteration of a loop.

One thing I found interesting was how I could draw all 21
connections using a single loop instead of writing 21
individual drawing commands.

### Challenges I Encountered

One of my biggest challenges was understanding where to place
certain lines of code within nested loops.

Initially, I created my list inside the inner loop, which
would have reset the list every time a new landmark was
processed.

I also attempted to access coordinates before the program
had finished collecting them, which could have resulted
in an error.

Another mistake I made was assuming that every consecutive
landmark should be connected. I realized that each finger
has its own sequence of landmarks.

### How I Solved Them

I used AI-assisted guidance to understand how the placement
of code affects the execution of nested loops and to help
implement the landmark connection loop.

I began thinking about how many times each section of my
code should execute. For example, I needed to create one
list per hand, but append coordinates 21 times per hand.

This helped me better understand the indentation in Python
and the order in which a program executes instructions.

### What I Want to Improve

My next goal is to distinguish between left and right hands
and display that information directly on the webcam.

I also want to measure the program's performance by calculating
its frames per second.

### Result

![Hand Skeleton](../assets/screenshots/hand_skeleton.png)