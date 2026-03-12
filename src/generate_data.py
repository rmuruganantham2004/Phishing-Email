import pandas as pd
import os

def generate_synthetic_data():
    data = [
        # Phishing
        ("Update your bank account information immediately to avoid suspension.", 1),
        ("You have won a $1000 gift card! Click here to claim.", 1),
        ("Urgent: Your account has been compromised. Reset password now.", 1),
        ("Congratulations! You are selected for a lucky draw. Contact us.", 1),
        ("Verify your identity by clicking the link below.", 1),
        ("Your subscription will expire today. Renew now to avoid service interruption.", 1),
        ("Action required: Unusual login detected in your account.", 1),
        ("Win a free trip to Hawaii! Just enter your details.", 1),
        ("Important message regarding your recent transaction. Click to view.", 1),
        ("Secure your account with our new security update. Follow link.", 1),
        
        # Legitimate
        ("Hey, are we still meeting for lunch tomorrow?", 0),
        ("The project report is attached for your review.", 0),
        ("Meeting invite: Weekly sync on Friday at 10 AM.", 0),
        ("Your Amazon order has been shipped and will arrive Tuesday.", 0),
        ("Can you please send me the updated slides for the presentation?", 0),
        ("Thanks for the help with the coding task yesterday.", 0),
        ("The team outing has been scheduled for next month.", 0),
        ("Please find the minutes of the meeting in the shared drive.", 0),
        ("Your monthly utility bill is now available for viewing.", 0),
        ("Happy Birthday! Wishing you a great year ahead.", 0)
    ]
    
    # Expand the data to make it slightly more substantial
    data = data * 50 # 1000 samples
    
    df = pd.DataFrame(data, columns=['text', 'label'])
    
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/emails.csv', index=False)
    print(f"Generated synthetic dataset with {len(df)} samples at data/emails.csv")

if __name__ == "__main__":
    generate_synthetic_data()
