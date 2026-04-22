import os

# 1. Path to your dataset folder (Ensure you run this from the 'archive' directory)
base_dir = './b' 

# 2. The Complete 41-Class Gurmukhi Dictionary
gurmukhi_map = {
    # Core Vowels
    '1': 'ੳ', '2': 'ਅ', '3': 'ੲ', 
    
    # Consonants Row 1
    '4': 'ਸ', '5': 'ਹ',
    
    # Consonants Row 2 (Kakka line)
    '6': 'ਕ', '7': 'ਖ', '8': 'ਗ', '9': 'ਘ', '10': 'ਙ',
    
    # Consonants Row 3 (Chacha line)
    '11': 'ਚ', '12': 'ਛ', '13': 'ਜ', '14': 'ਝ', '15': 'ਞ',
    
    # Consonants Row 4 (Tainka line)
    '16': 'ਟ', '17': 'ਠ', '18': 'ਡ', '19': 'ਢ', '20': 'ਣ',
    
    # Consonants Row 5 (Tatta line)
    '21': 'ਤ', '22': 'ਥ', '23': 'ਦ', '24': 'ਧ', '25': 'ਨ',
    
    # Consonants Row 6 (Pappa line)
    '26': 'ਪ', '27': 'ਫ', '28': 'ਬ', '29': 'ਭ', '30': 'ਮ',
    
    # Consonants Row 7 (Yayya line)
    '31': 'ਯ', '32': 'ਰ', '33': 'ਲ', '34': 'ਵ', '35': 'ੜ',
    
    # Additional Consonants (Naveen Varg - dotted letters)
    '36': 'ਸ਼', '37': 'ਖ਼', '38': 'ਗ਼', '39': 'ਜ਼', '40': 'ਫ਼', '41': 'ਲ਼'
}

# 3. The Batch Renaming Process
print("Starting Gurmukhi folder renaming...\n")

success_count = 0
skip_count = 0
error_count = 0

for old_name, new_name in gurmukhi_map.items():
    old_path = os.path.join(base_dir, old_name)
    new_path = os.path.join(base_dir, new_name)

    # Check if the old numbered folder exists
    if os.path.exists(old_path):
        try:
            os.rename(old_path, new_path)
            print(f"✅ Renamed: Folder '{old_name}' -> '{new_name}'")
            success_count += 1
        except FileExistsError:
            print(f"⚠️ Skipped: Folder '{new_name}' already exists.")
            skip_count += 1
        except Exception as e:
            print(f"❌ Error renaming '{old_name}': {e}")
            error_count += 1
    else:
        # If the folder doesn't exist, it might have already been renamed in a previous run
        if os.path.exists(new_path):
            print(f"⏩ Already Done: Folder '{new_name}' is already properly named.")
            skip_count += 1
        else:
            print(f"❓ Missing: Could not find folder '{old_name}' or '{new_name}'.")

print("\n--- Summary ---")
print(f"Successfully renamed: {success_count}")
print(f"Skipped/Already done: {skip_count}")
print(f"Errors: {error_count}")