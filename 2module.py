import pandas as pd
import string
import math


def predprocess(email):
    email = str(email).lower()
    r = ""
    for i in email:
        if i.isalnum() or i.isspace():
            r += i
    slova = r.split()
    ynic_slova = set(slova)
    return ynic_slova

def classify(email,P_spam,P_ham,N_spam,N_ham,spam_word_counts,ham_word_counts):
    ynic_slova = predprocess(email)
    log_p_spam = math.log(P_spam)
    log_p_ham = math.log(P_ham)
    for w in ynic_slova:
        P_word_spam = (spam_word_counts.get(w, 0) + 1) / (N_spam + 2)
        P_word_ham = (ham_word_counts.get(w, 0) + 1) / (N_ham + 2)
        log_p_spam += math.log(P_word_spam)
        log_p_ham += math.log(P_word_ham)
    if log_p_spam > log_p_ham:
        return "spam"
    else:
        return "ham" 
    

df = pd.read_csv('enron_spam_data.csv')
train_df = df.sample(frac=0.8, random_state=42)
test_df = df.drop(train_df.index)
N_spam = 0
N_ham = 0
for i in train_df['Spam/Ham']:
    if i == "spam":
        N_spam+=1
    else:
        N_ham+=1 
N_total = N_spam + N_ham 
P_spam = N_spam/N_total
P_ham = N_ham/N_total
spam_word_counts = {}
ham_word_counts = {}
for i in train_df.index:
    if train_df.at[i,'Spam/Ham'] == "spam":
        for y in predprocess(train_df.at[i,'Message']):
            if spam_word_counts.get(y) == None:
                spam_word_counts[y] = 1
            else:
                spam_word_counts[y]+=1
    if train_df.at[i,'Spam/Ham'] == "ham":
        for y in predprocess(train_df.at[i,'Message']):
            if ham_word_counts.get(y) == None:
                ham_word_counts[y] = 1
            else:
                ham_word_counts[y]+=1

TP = 0
TN = 0
FP = 0
FN = 0
for i in test_df.index:
    if classify(test_df.at[i, 'Message'],P_spam,P_ham,N_spam,N_ham,spam_word_counts,ham_word_counts) == "spam" and test_df.at[i, 'Spam/Ham'] == "spam":
        TP+=1 
    elif classify(test_df.at[i, 'Message'],P_spam,P_ham,N_spam,N_ham,spam_word_counts,ham_word_counts) == "ham" and test_df.at[i, 'Spam/Ham'] == "ham":
        TN+=1
    elif classify(test_df.at[i, 'Message'],P_spam,P_ham,N_spam,N_ham,spam_word_counts,ham_word_counts) == "spam" and test_df.at[i, 'Spam/Ham'] == "ham":
        FP+=1
    elif classify(test_df.at[i, 'Message'],P_spam,P_ham,N_spam,N_ham,spam_word_counts,ham_word_counts) == "ham" and test_df.at[i, 'Spam/Ham'] == "spam":
        FN+=1 
toch = (TP + TN) / (TP + TN + FP + FN)
feeling = TP / (TP + FN)
specificity = TN / (TN + FP) 
print(toch,feeling,specificity)
