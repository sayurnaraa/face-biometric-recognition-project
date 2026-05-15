
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load the dataset
df = pd.read_csv("data.csv") [cite: 65]

# Step 2: Show the data in the console
print("--- Face Biometric Recognition Dataset ---")
print(df) [cite: 65]

# Step 3: Check if prediction matches actual identity
df["RecognitionStatus"] = df["ActualIdentity"] == df["PredictedIdentity"] [cite: 65]

# Step 4: Work out the accuracy percentage
acc = accuracy_score(df["ActualIdentity"], df["PredictedIdentity"])
print("\nAccuracy Result:")
print(f"{round(acc * 100, 2)}%") [cite: 65]

# Step 5: Show status results
print("\nIndividual Results Table:")
print(df[["SampleID", "ActualIdentity", "PredictedIdentity", "SimilarityScore", "RecognitionStatus"]]) [cite: 65]

# Step 6 & 7: Print detailed reports for methodology
print("\n--- Confusion Matrix ---")
print(confusion_matrix(df["ActualIdentity"], df["PredictedIdentity"])) [cite: 65]

print("\n--- Classification Report ---")
print(classification_report(df["ActualIdentity"], df["PredictedIdentity"])) [cite: 65]

# Step 8: Get the average similarity score
avg_sim = df["SimilarityScore"].mean()
print(f"\nAverage Similarity Score: {round(avg_sim, 2)}") [cite: 65]

# Step 9: Logic for interpretation based on tutorial rubric
if acc >= 0.90:
    result_text = "The face biometric recognition system has high accuracy."
elif acc >= 0.70:
    result_text = "The face biometric recognition system has moderate accuracy."
else:
    result_text = "The face biometric recognition system has low accuracy."

print("\nResearch Conclusion:")
print(result_text) [cite: 65, 66]

# Step 10: Export the results to CSV for submission
# (Doing this before plt.show to make sure it saves immediately)
df.to_csv("recognition_result.csv", index=False) [cite: 66]

# Step 11: Create and save the chart
plt.figure(figsize=(10, 6))
plt.bar(df["SampleID"], df["SimilarityScore"], color='skyblue')
plt.title("Face Recognition Similarity Score Analysis")
plt.xlabel("Sample ID")
plt.ylabel("Similarity Score")
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

# Save image first so it's ready for upload
plt.savefig("similarity_score_chart.png") [cite: 66]
print("\nFiles 'recognition_result.csv' and 'similarity_score_chart.png' have been generated.")

# Display the plot
plt.show() [cite: 66]