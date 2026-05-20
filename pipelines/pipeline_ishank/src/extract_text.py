import pdfplumber
import os
import re


def extract_text_from_pdf(pdf_path):
    paragraphs = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):

            # Try to detect two-column layout by checking word x-positions
            words = page.extract_words()
            text = None

            if words:
                x_positions = [w["x0"] for w in words]
                page_width = page.width
                mid = page_width / 2

                # Check if words cluster into two columns
                left_words = [w for w in words if w["x1"] < mid - 20]
                right_words = [w for w in words if w["x0"] > mid + 20]

                if len(left_words) > 10 and len(right_words) > 10:
                    # Two-column layout — extract each column separately
                    left_bbox = (0, 0, mid - 20, page.height)
                    right_bbox = (mid + 20, 0, page_width, page.height)

                    left_text = page.crop(left_bbox).extract_text() or ""
                    right_text = page.crop(right_bbox).extract_text() or ""
                    text = left_text + "\n\n" + right_text
                else:
                    text = page.extract_text()
            else:
                text = page.extract_text()

            if not text:
                continue

            chunks = re.split(r'\n{2,}', text)

            for chunk in chunks:
                lines = chunk.split('\n')
                cleaned_lines = []

                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    if re.match(r'^\d+$', line):
                        continue
                    if len(line) < 20:
                        continue
                    cleaned_lines.append(line)

                if not cleaned_lines:
                    continue

                paragraph = ' '.join(cleaned_lines)

                if len(paragraph.split()) > 150:
                    sentences = re.split(r'(?<=[.!?])\s+', paragraph)
                    current_chunk = []
                    current_word_count = 0

                    for sentence in sentences:
                        word_count = len(sentence.split())
                        if current_word_count + word_count > 100 and current_chunk:
                            combined = ' '.join(current_chunk)
                            if len(combined.split()) > 20:
                                paragraphs.append(combined)
                            current_chunk = [sentence]
                            current_word_count = word_count
                        else:
                            current_chunk.append(sentence)
                            current_word_count += word_count

                    if current_chunk:
                        combined = ' '.join(current_chunk)
                        if len(combined.split()) > 20:
                            paragraphs.append(combined)
                else:
                    if len(paragraph.split()) > 20:
                        paragraphs.append(paragraph)

    return paragraphs


if __name__ == "__main__":
    papers_folder = "papers"
    pdf_files = [f for f in os.listdir(papers_folder) if f.endswith('.pdf')]

    if not pdf_files:
        print("No PDF files found in papers/ folder.")
    else:
        pdf_path = os.path.join(papers_folder, pdf_files[0])
        print(f"Testing on: {pdf_path}")
        paragraphs = extract_text_from_pdf(pdf_path)
        print(f"\nFound {len(paragraphs)} paragraphs\n")
        print("--- First 5 paragraphs ---")
        for i, p in enumerate(paragraphs[:5]):
            print(f"\n[{i+1}] ({len(p.split())} words)")
            print(p[:300])