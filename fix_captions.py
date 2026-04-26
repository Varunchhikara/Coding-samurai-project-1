input_file = "dataset/Flickr8k_text/Flickr8k.token.txt"
output_file = "dataset/Flickr8k_text/fixed.txt"

with open(input_file, 'r', encoding='utf-8') as f, open(output_file, 'w', encoding='utf-8') as out:
    next(f)  

    for line in f:
        parts = line.strip().split(',', 1)
        if len(parts) == 2:
            img, cap = parts
            out.write(f"{img}#0\t{cap}\n")

print("Fixed captions file created successfully.")