# -*- coding: utf-8 -*-
"""

Script to create synthetic OCR errors from clean input

"""


from create_training_data_utils import add_oversegmentation
from create_training_data_utils import add_word_segmentation
from create_training_data_utils import add_undersegmentation
from create_training_data_utils import add_misrecognition
from create_training_data_utils import add_missing_char
from create_training_data_utils import add_halluzination
from tqdm import tqdm
tqdm.pandas() # enables progress bar in pandas operations

import random
import pandas as pd
import argparse
import spacy
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-f", "--filename", type=str)
parser.add_argument("-o ", "--output_name", type=str)
parser.add_argument("-l ", "--level", type=int)
parser.add_argument("-n", "--sample_size", type=int)
parser.add_argument("-p", "--path", type=int)

# variables
args = parser.parse_args()
filename = args.filename
output_name = args.output_name
level = args.level
n_sents  = args.sample_size
path = args.path

filepath = path + filename

# read in clean data
df = pd.read_csv(filepath, index_col=False, engine="python")
df = df.sample(n_sents, random_state=288)

# Using spacy tokenizer
nlp = spacy.load('de_dep_news_trf', exclude=["tagger", "parser", "ner", "lemmatizer"])

# alternative tokenization
print("alternative tokenization procedure")
sents = df["sentence"].to_list()
tokens = []
for doc in tqdm(nlp.pipe(sents, batch_size = 1024), total=len(sents)):
    tokens.append([token.text for token in doc])

df['tokens'] = tokens

def disturber_of_the_peace(tokens):
    res = tokens.copy()

    # calculate level of disturbance based on sentence length
    n_char = len("".join(res))

    # medium disturbance setting:
    # level = 1 + (n_char // 25)
    # high disturbance:
    level = 2 + (n_char // 15)
    print(res)
    print(n_char)
    print(level)
    i = 1
    while(i <= level):
        ran = random.choice(range(6))
        
        if ran == 0:
            res = add_oversegmentation(res)
        
        if ran == 1:
            res = add_word_segmentation(res)
            
        if ran == 2:
            res = add_undersegmentation(res)
                    
        if ran == 3:
            res = add_misrecognition(res)

        if ran == 4:
            res = add_missing_char(res)
        
        if ran == 5:
            res = add_halluzination(res)
        
        i = i + 1

    return(res)
            
print(df["tokens"])
 
print(" -- creating synthetic data -- ")           
df["synth_data"] = df["tokens"].progress_apply(disturber_of_the_peace)

print(df.head)

# turn back to sentence string
df["synth_data_sent"] = df["synth_data"].progress_apply(" ".join)   
print(df.head)

# importing datetime module
import time
curr_time = time.strftime("%m_%d_%H_%M", time.localtime())
 

# make it easier, just input and targets: 
df_final = df[['sentence', 'synth_data_sent']]

df_final.rename(columns = {'sentence':'targets', 'synth_data_sent':'inputs'}, inplace = True)

curr_time = time.strftime("%m_%d_%H_%M", time.localtime())
 
filename2 = output_name + "_" + str(n_sents) + "_" + str(curr_time) + ".csv"

print(" -- exporting data -- ")           
df_final.to_csv(filename2 , encoding = "utf-8")

