# -*- coding: utf-8 -*-
"""
Util functions for creating different OCR errors synthetically
"""

import re
import random
import string


# oversegmentation
def add_oversegmentation(tokens, min_length = 3):
    
    segmentations = ["- ", " ", " "] # make " " more likely
    segmentation_token = random.choice(segmentations)
    res = tokens.copy()

    # randomly select a word that is not very short
    tok = [tok for tok in tokens if len(tok) > min_length]
    
    if not tok:
        return(res)
    
    tok = random.choice(tok)
    
    ind = tokens.index(tok)

    # add oversegmentation
    l_tok = len(tok)

    t = tok[0:int(l_tok/2)] + segmentation_token + tok[int(l_tok/2):l_tok]
    
    # replace in token list
    res[ind] = t

    return(res)
    

def add_word_segmentation(tokens):
# function that inserts complete segmentation of a word, e.g. from
# "Test" to "T e s t"
    res = tokens.copy()
    l_toks = len(res)
    
    if l_toks < 1:
        print("empty string, no word segmentation done.")
        return(res)
    
    elif l_toks < 2:
        sel = l_toks
    
    else: 
        # select one randomly to glue to the next (range - 1 to skip punctuation)
        sel = random.choice(range(l_toks - 1))
    
    # combine
    try:
        toks_new = res[sel]
    except IndexError:
        print("index error, return original tokens")
        return(res)

    toks_new = res[sel]
    toks_new = " ".join(toks_new)
    
    res = res[0:sel] + [toks_new] + res[sel+1:]
    return(res)
    

def add_undersegmentation(tokens):
    res = tokens.copy()
    l_toks = len(res)
    
    if l_toks < 3:
        sel = l_toks
    
    else: 
        # select one randomly to glue to the next (range - 2 to skip last word and punctuation)
        sel = random.choice(range(l_toks - 2))

    # combine 
    toks_new = "".join(res[sel:sel+2])
    res = res[0:sel] + [toks_new] + res[sel+2:]
    return(res)
    


def add_misrecognition(tokens):
    # get random character
    rchar = random.choice(string.printable)
    
    res = tokens.copy()
    l_toks = len(res)

    if l_toks < 1:
        print(l_toks)
        return(res)
    
    sel_tok = random.choice(range(l_toks))
    
    try: 
        tok = res[sel_tok]
    except IndexError:
        print("index error, return original tokens")
        return(res)

    try: 
        sel_char = random.choice(range(len(tok)))
        new_tok = tok[:sel_char] + rchar + tok[sel_char+1:]
    except IndexError:
        print("index error, return original tokens")
        return(res)

    res = res[0:sel_tok] + [new_tok] + res[sel_tok+1:]
    return(res)
    



def add_missing_char(tokens):
    res = tokens.copy()
    l_toks = len(res)
    
    sel_tok = random.choice(range(l_toks))
    
    try:
        tok = res[sel_tok]
    except IndexError:
        print("index error, return original tokens")
        return(res)
    
    try:
        sel_char = random.choice(range(len(tok)))
    except IndexError:
        print("index error, return original tokens")
        return(res)

    new_tok = tok[:sel_char] + tok[sel_char+1:]
    res = res[0:sel_tok] + [new_tok] + res[sel_tok+1:]
    return(res)


def add_halluzination(tokens):

    res = tokens.copy()
    l_toks = len(res)
    
    # get random character
    rchar = random.choice(string.printable)
    sel_tok = random.choice(range(l_toks))
    res = res[:sel_tok] + [rchar] + res[sel_tok:]
    
    return(res)




# combine data in format for training
def mess(token):
    res = token.copy()
    res = add_undersegmentation(res)
    res = add_missing_char(res)
    res = add_oversegmentation(res)
    res = add_halluzination(res)
    res = add_word_segmentation(res)
    return(res)





