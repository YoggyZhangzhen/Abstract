import os
import pathlib
import sys

abs_path = pathlib.Path(__file__).parent.absolute()
sys.path.append(sys.path.append(abs_path))


def read_samples(filename):
    # Read the data file and return a sample list.
    samples = []
    with open(filename, 'r', encoding='utf8') as f:
        for line in f:
            samples.append(line.strip())
        return samples

def write_samples(samples, file_path, opt='w'):
    # Write the samples into a file.
    with open(file_path, opt, encoding='utf8') as f:
        for line in samples:
            f.write(line)
            f.write('\n')

def isChinese(word):
    for ch in word:
        if '\u4e00' <= ch <= '\u9fff':
            return True
    
    return False

