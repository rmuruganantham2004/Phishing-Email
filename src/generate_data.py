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
        
        # Legitimate / Professional
        ("Hey, are we still meeting for lunch tomorrow?", 0),
        ("The project report is attached for your review. Let me know if you have any questions.", 0),
        ("Meeting invite: Weekly sync on Friday at 10 AM in the main conference room.", 0),
        ("Your Amazon order has been shipped and will arrive Tuesday. Track your package here.", 0),
        ("Can you please send me the updated slides for the presentation by EOD?", 0),
        ("Thanks for the help with the coding task yesterday. The fix is now in production.", 0),
        ("The team outing has been scheduled for next month. Please RSVP by Friday.", 0),
        ("Please find the minutes of the meeting in the shared drive for your reference.", 0),
        ("Your monthly utility bill is now available for viewing. Payment is due by the 15th.", 0),
        ("Happy Birthday! Wishing you a great year ahead and much success.", 0),
        ("Please review the proposed architectural changes for the new microservices layer.", 0),
        ("I've completed the code review for PR #123. Excellent work on the unit tests.", 0),
        ("Reminder: Our quarterly all-hands meeting starts in 15 minutes. See you there.", 0),
        ("The server maintenance is scheduled for Sunday morning between 2 AM and 4 AM.", 0),
        ("Could you please provide feedback on the draft proposal for the marketing campaign?", 0),
        ("The travel itinerary for your upcoming business trip is attached to this email.", 0),
        ("Welcome to the team! We are excited to have you on board as our new lead engineer.", 0),
        ("Regarding our discussion earlier, I've updated the contract terms as requested.", 0),
        ("Just a quick note to say thank you for your contribution to the charity event.", 0),
        ("The latest version of the software includes several security patches and performance improvements.", 0)
    ]
    
    # Expand the data to make it slightly more substantial
    data = data * 50 # 1000 samples
    
    df = pd.DataFrame(data, columns=['text', 'label'])
    
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/emails.csv', index=False)
    print(f"Generated synthetic dataset with {len(df)} samples at data/emails.csv")

if __name__ == "__main__":
    generate_synthetic_data()
