import json
import os
import sys
import re
from pathlib import Path
import shutil

def load_replacements(json_file):
    """Загрузить замены из JSON файла"""
    with open(json_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def apply_replacements(content, replacements):
    """Применить замены к содержимому с учетом контекста"""
    # Группируем замены по типу для более точной обработки
    word_keys = []      # Отдельные слова
    partial_keys = []   # Частичные совпадения
    special_keys = []   # Специальные случаи
    
    for key in replacements.keys():
        # Специальные случаи: даты, номера с дефисами
        if re.match(r'^\d+[\.\-]\d+[\.\-]?\d*$', key) or re.match(r'^\d+[\.,]\d+$', key):
            special_keys.append(key)
        # Целые числа
        elif re.match(r'^\d+$', key):
            word_keys.append(key)
        # Слова с заглавной буквы
        elif re.match(r'^[А-ЯЁ][а-яё]+$', key) or re.match(r'^[A-Z][a-z]+$', key):
            word_keys.append(key)
        # Составные названия
        elif re.match(r'^[А-ЯЁа-яёA-Za-z\s\-]+$', key) and len(key) > 3:
            word_keys.append(key)
        # Все остальное
        else:
            partial_keys.append(key)
    
    # Обрабатываем в порядке: специальные, частичные, слова
    for key in sorted(special_keys, key=len, reverse=True):
        replacement = replacements[key]
        content = content.replace(key, replacement)
    
    for key in sorted(partial_keys, key=len, reverse=True):
        replacement = replacements[key]
        content = content.replace(key, replacement)
    
    for key in sorted(word_keys, key=len, reverse=True):
        replacement = replacements[key]
        pattern = r'(?<![А-ЯЁа-яёA-Za-z0-9])' + re.escape(key) + r'(?![А-ЯЁа-яёA-Za-z0-9])'
        content = re.sub(pattern, replacement, content)
    
    return content

def ensure_output_dir(output_dir, clean_existing=False):
    """Создать/очистить целевую директорию"""
    if clean_existing and os.path.exists(output_dir):
        try:
            for item in os.listdir(output_dir):
                item_path = os.path.join(output_dir, item)
                if os.path.isfile(item_path) and item.lower().endswith('.txt'):
                    os.remove(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
            print(f"✓ Очищена целевая директория: {output_dir}")
        except Exception as e:
            print(f"✗ Ошибка при очистке директории: {e}")
            return False
    
    if not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir)
            print(f"✓ Создана целевая директория: {output_dir}")
        except Exception as e:
            print(f"✗ Ошибка при создании директории: {e}")
            return False
    
    return True

def process_file(input_file, output_file, replacements):
    """Обработать один TXT файл и сохранить в целевую папку"""
    try:
        # Читаем исходный файл
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        modified_content = apply_replacements(content, replacements)
        
        # Записываем в целевой файл
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(modified_content)
        
        # Проверяем изменения
        if original_content == modified_content:
            return True, {"changed": False, "replacements": 0}
        
        # Подсчитываем замены
        replacements_count = 0
        for pattern, replacement in replacements.items():
            # Для слов используем поиск с границами
            if re.match(r'^[А-ЯЁа-яёA-Za-z\s\-]+$', pattern):
                word_pattern = r'(?<![А-ЯЁа-яёA-Za-z0-9])' + re.escape(pattern) + r'(?![А-ЯЁа-яёA-Za-z0-9])'
                matches = re.findall(word_pattern, original_content)
                replacements_count += len(matches)
            else:
                replacements_count += original_content.count(pattern)
        
        return True, {"changed": True, "replacements": replacements_count}
        
    except UnicodeDecodeError:
        return False, "Ошибка кодировки (используйте UTF-8)"
    except Exception as e:
        return False, str(e)

def find_txt_files(input_dir):
    """Найти все TXT файлы в директории и поддиректориях"""
    txt_files = []
    
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith('.txt'):
                txt_files.append(Path(root) / file)
    
    return txt_files

def generate_output_filename(input_file, input_dir, index):
    """Сгенерировать имя для выходного файла"""
    # Получаем имя файла без пути
    filename = input_file.name
    
    # Если файл находится во вложенной папке, добавляем префикс
    if input_file.parent != Path(input_dir):
        # Создаем префикс из имен папок (без пробелов и специальных символов)
        rel_path = input_file.relative_to(input_dir)
        parent_parts = list(rel_path.parent.parts)
        prefix = "_".join(parent_parts) + "_"
        return f"{prefix}{filename}"
    
    return filename

def main():
    """Основная функция"""
    if len(sys.argv) != 4:
        print("=" * 60)
        print("ЗАМЕНА ТЕКСТА В TXT ФАЙЛАХ")
        print("=" * 60)
        print("\nИспользование:")
        print("  python replace_text.py <json_file> <input_dir> <output_dir>")
        print("\nАргументы:")
        print("  json_file    - JSON файл с заменяемыми ключами и значениями")
        print("  input_dir    - Папка с исходными TXT файлами")
        print("  output_dir   - Папка для сохранения измененных TXT файлов")
        print("\nПример:")
        print("  python replace_text.py replacements.json ./articles ./modified")
        print("\nПримечания:")
        print("  - Обрабатываются только файлы с расширением .txt")
        print("  - Все файлы сохраняются прямо в output_dir (без подпапок)")
        print("  - Исходные файлы не изменяются")
        print("=" * 60)
        sys.exit(1)
    
    json_file = sys.argv[1]
    input_dir = sys.argv[2]
    output_dir = sys.argv[3]
    
    # Проверяем аргументы
    errors = []
    
    if not os.path.exists(json_file):
        errors.append(f"JSON файл '{json_file}' не найден")
    
    if not os.path.exists(input_dir):
        errors.append(f"Исходная директория '{input_dir}' не найдена")
    elif not os.path.isdir(input_dir):
        errors.append(f"'{input_dir}' не является директорией")
    
    if os.path.exists(output_dir) and os.path.isfile(output_dir):
        errors.append(f"Целевой путь '{output_dir}' является файлом, а не директорией")
    
    # Проверяем, что директории разные
    if os.path.exists(input_dir) and os.path.exists(output_dir):
        try:
            abs_input = os.path.abspath(input_dir)
            abs_output = os.path.abspath(output_dir)
            if abs_input == abs_output:
                errors.append("Исходная и целевая директории не могут быть одинаковыми!")
        except:
            pass
    
    if errors:
        print("Ошибки в аргументах:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)
    
    # Запрашиваем очистку целевой директории если она существует и не пуста
    clean_existing = False
    if os.path.exists(output_dir):
        txt_files_in_output = [f for f in os.listdir(output_dir) 
                              if os.path.isfile(os.path.join(output_dir, f)) 
                              and f.lower().endswith('.txt')]
        if txt_files_in_output:
            print(f"\nВ целевой директории '{output_dir}' найдено {len(txt_files_in_output)} TXT файлов.")
            response = input("Очистить директорию перед обработкой? (y/N): ").strip().lower()
            if response in ['y', 'yes', 'да', 'д']:
                clean_existing = True
    
    # Создаем/очищаем целевую директорию
    if not ensure_output_dir(output_dir, clean_existing):
        sys.exit(1)
    
    # Загружаем замены
    print(f"\nЗагружаем замены из '{json_file}'...")
    try:
        replacements = load_replacements(json_file)
        print(f"✓ Загружено {len(replacements)} замен")
    except json.JSONDecodeError as e:
        print(f"✗ Ошибка в формате JSON файла: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"✗ Ошибка при загрузке JSON: {e}")
        sys.exit(1)
    
    # Находим TXT файлы
    print(f"\nПоиск TXT файлов в '{input_dir}'...")
    txt_files = find_txt_files(input_dir)
    
    if not txt_files:
        print(f"✗ В директории '{input_dir}' не найдено TXT файлов")
        sys.exit(1)
    
    print(f"✓ Найдено {len(txt_files)} TXT файлов")
    print("-" * 60)
    
    # Обрабатываем файлы
    successful = 0
    failed = 0
    unchanged = 0
    total_replacements = 0
    
    for i, input_file in enumerate(txt_files, 1):
        # Генерируем имя для выходного файла
        output_filename = generate_output_filename(input_file, input_dir, i)
        output_file = Path(output_dir) / output_filename
        
        # Проверяем, не будет ли конфликта имен
        counter = 1
        original_name = output_filename
        while output_file.exists():
            name_without_ext = Path(original_name).stem
            ext = Path(original_name).suffix
            output_filename = f"{name_without_ext}_{counter}{ext}"
            output_file = Path(output_dir) / output_filename
            counter += 1
        
        print(f"[{i:3d}/{len(txt_files):3d}] {input_file.name:<35} -> {output_filename:<35}", end='')
        
        success, result = process_file(input_file, output_file, replacements)
        
        if success:
            if result["changed"]:
                print(f" ✓ замен: {result['replacements']:3d}")
                successful += 1
                total_replacements += result["replacements"]
            else:
                print(f" - без изменений")
                unchanged += 1
        else:
            print(f" ✗ {result}")
            failed += 1
    
    # Выводим итоговую статистику
    print("\n" + "=" * 60)
    print("ИТОГОВАЯ СТАТИСТИКА")
    print("=" * 60)
    print(f"{'Обработано с изменениями:':<35} {successful:>5}")
    print(f"{'Без изменений:':<35} {unchanged:>5}")
    print(f"{'С ошибками:':<35} {failed:>5}")
    print(f"{'Всего файлов:':<35} {len(txt_files):>5}")
    print(f"{'Всего замен:':<35} {total_replacements:>5}")
    print("-" * 60)
    print(f"{'Исходная директория:':<35} {input_dir}")
    print(f"{'Целевая директория:':<35} {output_dir}")
    print("=" * 60)
    
    if failed == 0:
        print("\n✅ Обработка завершена успешно!")
        
        # Показываем несколько примеров
        if successful > 0:
            print("\nПримеры обработанных файлов:")
            output_files = sorted([f for f in os.listdir(output_dir) 
                                  if os.path.isfile(os.path.join(output_dir, f)) 
                                  and f.lower().endswith('.txt')])
            
            for i, filename in enumerate(output_files[:5]):  # Показываем первые 5
                filepath = os.path.join(output_dir, filename)
                size = os.path.getsize(filepath)
                print(f"  {filename:<40} ({size:,} байт)")
            
            if len(output_files) > 5:
                print(f"  ... и ещё {len(output_files) - 5} файлов")
    else:
        print(f"\n⚠️  Обработка завершена с ошибками в {failed} файлах")

if __name__ == "__main__":
    main()