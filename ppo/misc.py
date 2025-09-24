import numpy as np

def find_mean_and_std():

    with open('obs_store_no_rain.txt', 'r') as f:
        data = f.read()
    data_s = data.split('[')

    arrs = []
    for line in data_s:
        if len(line) > 0:
            arr = []
            elems = line.split(' ')
            for elem in elems:
                try:
                    if len(elem) > 1 and elem[0] != '"':
                        if elem.endswith('\n') or elem.endswith(']'):
                            elemm = elem[:-1]
                            arr.append(eval(elemm))
                        elif len(elem) > 1:
                            arr.append(eval(elem))
                except:
                    print(elem)
            if len(arr) != 18:
                print(arr)
            arrs.append(arr)

    objs = np.array(arrs)
    mean = np.mean(objs, axis=0).tolist()
    std = np.std(objs, axis=0).tolist()
    mean_ = [round(num, 4) for num in mean]
    std_ = [round(num, 4) for num in std]
    print(mean_)
    print(std_)

if __name__=='__main__':
    find_mean_and_std()