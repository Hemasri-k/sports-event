# Import necessary libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.tree import DecisionTreeClassifier
from nltk.stem.snowball import SnowballStemmer

# Initialize SnowballStemmer for English language
englishStemmer = SnowballStemmer('english')

# Load the dataset
sentimentData = pd.read_csv('dataset.csv', header=None)
# Renaming the columns to be more descriptive
sentimentData.columns = ['ReviewText', 'ReviewSentiment']

# Display the first few rows of the dataframe
sentimentData.head()