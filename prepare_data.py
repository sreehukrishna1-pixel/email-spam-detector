
import tarfile
import csv
from pathlib import Path
from email import policy
from email.parser import BytesParser

# Function to extract readable text from an email
def extract_email_text(raw_email):

    message = BytesParser(policy=policy.default).parsebytes(raw_email)

    text_parts = []

    for part in message.walk():

        if part.get_content_type() == "text/plain":

            if part.get_content_disposition() == "attachment":
                continue

            try:
                content = part.get_content()

                if isinstance(content, str):
                    text_parts.append(content)

            except Exception:
                continue

    return " ".join(text_parts)


# Function to read emails from an archive
def read_emails(filename, label):

    emails = []

    with tarfile.open(filename, "r:bz2") as archive:

        for member in archive.getmembers():

            if not member.isfile():
                continue

            if Path(member.name).name.upper().startswith("README"):
                continue

            file = archive.extractfile(member)

            if file is None:
                continue

            raw_email = file.read()

            text = extract_email_text(raw_email)

            if text.strip():
                emails.append([label, text])

    return emails


# Read legitimate emails
ham_emails = read_emails(
    "20030228_easy_ham.tar.bz2", "ham"
)

# Read spam emails
spam_emails = read_emails(
    "20030228_spam.tar.bz2", "spam"
)

# Combine both datasets
all_emails = ham_emails + spam_emails

# Create CSV file
with open("spam.csv", "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow(["label", "message"])

    writer.writerows(all_emails)

print("Dataset created successfully!")

print("Ham emails:", len(ham_emails))
print("Spam emails:", len(spam_emails))
print("Total emails:", len(all_emails))
