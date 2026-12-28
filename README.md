# Pitch Classifier

**[Try the live app](https://cade-pitch-classifier.streamlit.app)**

Predicts a pitch's type from its velocity, spin, movement and release point.

- **83% accuracy** (0.74 macro F1) on pitchers the model never saw in training
- Split by pitcher, so no pitcher is in both the training and test sets
- Left-handed pitches are mirrored to match right-handed ones
- Knuckle curves are grouped with curveballs
- Biggest weakness: 71% of splitters are predicted as changeups

![Confusion matrix](confusion_matrix.png)

Built with Python, scikit-learn and Streamlit.
