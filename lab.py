
#count characters and digits in a string
s=input("Enter a string: ")
characters,digits=solve(s)
def solve(s):
    char=0
    digit=0
    for i in s:
        if i.isalpha():
            char+=1
        elif i.isdigit():
            digit+=1
    return char,digit