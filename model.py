import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

print("loading dataset...")

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

print(train.shape)
print(test.shape)

train["Reviews"] = train["Reviews"].fillna("")
test["Reviews"]= test["Reviews"].fillna("")

print("Creating TF-IDF vectors....")

vectorizer = TfidfVectorizer(
    lowercase = True,
    stop_words="english",
    strip_accents="unicode",
    max_features=80000,
    ngram_range=(1,2),
    min_df=2,
    max_df=0.95,
    sublinear_tf= True
)

train_vectors = vectorizer.fit_transform(train["Reviews"])
test_vectors = vectorizer.transform(test["Reviews"])

print("TF-IDF complete")


print("Generating recommendations....")

TOP_K =10
recommendations =[]

train_indices = train["Index"].values

for i in range(test_vectors.shape[0]):
    similarity = linear_kernel(test_vectors[i], train_vectors).ravel()
    top_indices = np.argpartition(similarity, -TOP_K)[-TOP_K:]
    top_indices = top_indices[np.argsort(similarity[top_indices])[::-1]]
    rec = train_indices[top_indices].tolist()

    recommendations.append(str(rec))

    if(i+1)%1000 ==0:
        print(f"{i+1}/{len(test)} completed")

submission = pd.DataFrame({
    "Index":test["Index"],
    "Index_list": recommendations
})

submission.to_csv("submission.csv", index = False)

print("Submission.csv generated successfully")


