import argparse # for parsing command-line arguments
import hashlib # for generating unique identifiers for each document based on its content
from pathlib import Path # for working with file paths in a platform-independent way
import fitz # PyMuPDF library for working with PDF files
from app.knowledge import embed, ensure_index # for embedding text and ensuring the Pinecone index exists

# to return the text in chunks of a specified size with a specified overlap. 
def chunks(text, size=1100, overlap=180): 
    text = ' '.join(text.split())
    step = size-overlap
    return [text[i:i+size] for i in range(0,len(text),step) if len(text[i:i+size]) > 80]


# The main function is the entry point of the script. It uses argparse to parse command-line arguments, specifically the path to the PDF file to be ingested. It checks if the specified PDF file exists and raises an error if it doesn't. The function then opens the PDF file using fitz, iterates through each page, and splits the text into chunks using the chunks function. For each chunk, it generates a unique key using SHA-256 hashing and prepares a batch of data to be upserted into the Pinecone index. If the batch size reaches 50, it embeds the text and upserts it into the index. After processing all pages, any remaining data in the batch is also upserted. Finally, it prints a message indicating that the ingestion is complete.
def main():
    parser = argparse.ArgumentParser() # to deine path to the file to be ingested.
    parser.add_argument('--pdf', default='data/medical_book.pdf')
    args = parser.parse_args()
    pdf = Path(args.pdf)
    if not pdf.exists():
        raise SystemExit(f'PDF not found: {pdf}')
    index = ensure_index()
    with fitz.open(pdf) as doc:
        batch = []
        for page_number, page in enumerate(doc, start=1):
            for part, content in enumerate(chunks(page.get_text()), start=1):
                key = hashlib.sha256(f'{pdf.name}:{page_number}:{part}:{content}'.encode()).hexdigest() # unique id 
                batch.append((key,content,{'page':page_number,'text':content,'file':pdf.name}))
                if len(batch) >= 50:
                    vectors = embed([b[1] for b in batch])
                    index.upsert(vectors=[{'id':b[0],'values':v,'metadata':b[2]} for b,v in zip(batch,vectors)])
                    batch=[]
            if page_number % 50 == 0:
                print(f'Indexed pages: {page_number}/{len(doc)}',flush=True)
        if batch:
            vectors=embed([b[1] for b in batch])
            index.upsert(vectors=[{'id':b[0],'values':v,'metadata':b[2]} for b,v in zip(batch,vectors)])
    print('Ingestion complete')
if __name__ == '__main__': main()

