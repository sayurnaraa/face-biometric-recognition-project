import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load and process data
data = pd.read_csv("data.csv")
data["RecognitionStatus"] = data["ActualIdentity"] == data["PredictedIdentity"]

# Calculate accuracy
accuracy = accuracy_score(data["ActualIdentity"], data["PredictedIdentity"])
print(f"Recognition Accuracy: {round(accuracy * 100, 2)}%")

# Generate Similarity Score Chart
plt.bar(data["SampleID"], data["SimilarityScore"])
plt.title("Face Recognition Similarity Score")
plt.ylabel("Similarity Score")
plt.ylim(0, 1)
plt.savefig("similarity_score_chart.png")
plt.show()

# Save updated results
data.to_csv("recognition_result.csv", index=False)