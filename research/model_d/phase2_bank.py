"""Phase 2 short answers. Only prompt, stop and budget go to generation."""
import re


_CAPITALS = (
    'Portugal Lisbon|Norway Oslo|Egypt Cairo|Kenya Nairobi|Canada Ottawa|Australia Canberra|'
    'Brazil Brasilia|Argentina Buenos Aires|Chile Santiago|Peru Lima|Colombia Bogota|Mexico Mexico City|'
    'Spain Madrid|Italy Rome|Austria Vienna|Germany Berlin|Sweden Stockholm|Finland Helsinki|'
    'Denmark Copenhagen|Greece Athens|Poland Warsaw|Hungary Budapest|Ireland Dublin|Iceland Reykjavik|'
    'India New Delhi|Thailand Bangkok|Vietnam Hanoi|Nepal Kathmandu|Pakistan Islamabad|China Beijing|'
    'Turkey Ankara|Morocco Rabat|Ghana Accra'
).split('|')

_SCIENCE = (
    'chemical symbol for sodium:Na|SI unit of force:newton|planet closest to the Sun:Mercury|'
    'chemical symbol for gold:Au|SI unit of energy:joule|gas most abundant in dry terrestrial air:nitrogen|'
    'organ that pumps blood in humans:heart|SI unit of power:watt|element with atomic number 6:carbon|'
    'process by which plants use light to produce sugars:photosynthesis|SI unit of frequency:hertz|'
    'chemical formula for methane:CH4|largest organ of the human body:skin|SI unit of electric current:ampere|'
    'element with atomic number 1:hydrogen|negatively charged particle in an atom:electron|'
    'chemical symbol for potassium:K|SI unit of pressure:pascal|nearest star to Earth:Sun|'
    'chemical formula for carbon dioxide:CO2|number of chromosomes in a typical human somatic cell:46|'
    'SI unit of electric charge:coulomb|planet known as the Red Planet:Mars|chemical symbol for iron:Fe|'
    'phase change from solid directly to gas:sublimation|SI unit of electrical resistance:ohm|'
    'element with atomic number 8:oxygen|chemical symbol for silver:Ag|SI unit of capacitance:farad|'
    'number of protons in helium:2|hardest natural mineral on the Mohs scale:diamond|'
    'chemical formula for ammonia:NH3|SI base unit of temperature:kelvin'
).split('|')

_WORDS = ('cedar amber willow harbor raven maple coral dune birch pearl river acorn '
          'spruce robin flint valley tulip meadow copper orchid willowbank moss jade '
          'ivy fern ocean hazel rose pine lotus stone violet elm').split()

# Paired languages, independent integer oracles. Domain: x >= 0, y > 0.
_TASKS = (
    ('twice x', lambda x, y: 2*x),
    ('the smaller input', min),
    ('the remainder of x divided by y', lambda x, y: x%y),
    ('the larger input', max),
    ('the absolute difference', lambda x, y: abs(x-y)),
    ('the area of a rectangle with sides x and y', lambda x, y: x*y),
    ('the perimeter of a rectangle with sides x and y', lambda x, y: 2*(x+y)),
    ('the number of full groups of y in x items', lambda x, y: x//y),
    ('the minimum boxes of capacity y needed for x items', lambda x, y: (x+y-1)//y),
    ('the last decimal digit of x', lambda x, y: x%10),
    ('the tens digit of x, zero if absent', lambda x, y: x//10%10),
    ('the integer mean rounded down', lambda x, y: (x+y)//2),
    ('the integer mean rounded up', lambda x, y: (x+y+1)//2),
    ('the cube of x', lambda x, y: x**3),
    ('the sum of integers from 0 through x', lambda x, y: x*(x+1)//2),
    ('the number of unordered pairs among x people', lambda x, y: x*(x-1)//2),
    ('the squared distance between x and y', lambda x, y: (x-y)**2),
    ('the sum of the squares of x and y', lambda x, y: x*x+y*y),
    ('x minus y, floored at zero', lambda x, y: max(0,x-y)),
    ('the smallest multiple of y at least x', lambda x, y: (x+y-1)//y*y),
    ('the greatest multiple of y at most x', lambda x, y: x//y*y),
    ('the bitwise XOR of the inputs', lambda x, y: x^y),
    ('the bitwise AND of the inputs', lambda x, y: x&y),
    ('the bitwise OR of the inputs', lambda x, y: x|y),
    ('the low four bits of x as an integer', lambda x, y: x&15),
    ('the hour on a 24-hour clock y hours after hour x modulo 24', lambda x, y: (x+y)%24),
    ('total minutes for x hours and y additional minutes', lambda x, y: 60*x+y),
    ('the one-based page containing zero-based index x at y items per page', lambda x, y: x//y+1),
    ('the number of items missing to reach target y from stock x, minimum zero', lambda x, y: max(y-x,0)),
    ('the next strictly greater even integer after x', lambda x, y: x+2-x%2),
    ('the difference of squares, x squared minus y squared', lambda x, y: x*x-y*y),
    ('the number of edges in a complete bipartite graph with parts x and y, plus one', lambda x, y: x*y+1),
    ('the zero-based flat index of row x, column y in a row-major grid of width 100', lambda x, y: 100*x+y),
)
_INPUTS = ((0,1),(1,1),(2,5),(5,2),(6,3),(9,9),(11,4),(16,7),(23,8),(48,13),(99,17),(123,32))


_COMPLETIONS = (
    ('Better late than ___.', 'never'),
    ('A picture is worth a thousand ___.', 'words'),
    ('She hit the nail on the ___.', 'head'),
    ('Every cloud has a silver ___.', 'lining'),
    ('The early bird catches the ___.', 'worm'),
    ('We were all in the same ___.', 'boat'),
    ('Actions speak louder than ___.', 'words'),
    ('He spilled the ___ and ruined the surprise.', 'beans'),
    ('A stitch in time saves ___.', 'nine'),
    ('The ball is in your ___.', 'court'),
    ('When it rains, it ___.', 'pours'),
    ('Do not judge a book by its ___.', 'cover'),
    ('That tiny fee was just the tip of the ___.', 'iceberg'),
    ('Two wrongs do not make a ___.', 'right'),
    ('All that glitters is not ___.', 'gold'),
    ('She knew the route like the back of her ___.', 'hand'),
    ('Too many cooks spoil the ___.', 'broth'),
    ('That expensive watch cost an arm and a ___.', 'leg'),
    ('Birds of a feather flock ___.', 'together'),
    ('We need to get our ducks in a ___.', 'row'),
    ('Look before you ___.', 'leap'),
    ('The pen is mightier than the ___.', 'sword'),
    ('He tried to make a mountain out of a ___.', 'molehill'),
    ('Where there is a will, there is a ___.', 'way'),
    ('The joke helped break the ___ at the meeting.', 'ice'),
    ('An apple a day keeps the doctor ___.', 'away'),
    ('Do not put all your eggs in one ___.', 'basket'),
    ('The two rivals finally buried the ___.', 'hatchet'),
    ('Rome was not built in a ___.', 'day'),
    ('A watched pot never ___.', 'boils'),
    ('We only visit once in a blue ___.', 'moon'),
    ('Necessity is the mother of ___.', 'invention'),
    ('People who live in glass houses should not throw ___.', 'stones'),
)

_NARRATIVES = (
    ('Mia lent Ben her kite. Ben passed it to Jo. Who now holds the kite?', 'Jo'),
    ('A coin lay in a cup. Leo put the cup in a box. Which container directly holds the coin?', 'cup'),
    ('Nora planned to take the bus but rode her bike instead. Which vehicle did she use?', 'bike'),
    ('Pia wore red gloves and a blue hat. She traded hats with Sam. What color are her gloves?', 'red'),
    ('Omar left the hall for the attic, then retraced his steps to the hall. Where is he now?', 'hall'),
    ('The gate was locked. Eve unlocked it but never opened it. Is it open or closed?', 'closed'),
    ('Kai hid a ring in a sock. While Kai was away, Ada moved it to a jar. Where did Kai hide it?', 'sock'),
    ('A play was set for Friday. Rain delayed it by one day. On which day did it run?', 'Saturday'),
    ('Finn ordered soup and bread. The waiter brought only the bread. What is missing?', 'soup'),
    ('Zoe put a letter in an envelope and sealed it. Max carried the envelope away. Who carried the letter?', 'Max'),
    ('A white wall was painted green, then yellow. What color was it just before the yellow coat?', 'green'),
    ('Lena fed the cat before walking the dog. Which animal did she tend to first?', 'cat'),
    ('Ivy and Ray boarded a train. Ray got off alone. Which of them remained aboard?', 'Ivy'),
    ('A lamp was off. Gus switched it on, then flipped the same switch again. Is it on or off?', 'off'),
    ('Tara packed a pear and a plum. She ate the plum on the way. Which fruit remains?', 'pear'),
    ('A ship sailed east until dusk, then reversed course. Which direction did it sail at night?', 'west'),
    ('Noel named his puppy Spot, then renamed it Pip. What was its original name?', 'Spot'),
    ('June borrowed a scarf from Ruth and returned it after dinner. Who has it now?', 'Ruth'),
    ('A candle burned until a gust blew it out. Nobody relit it. Is it lit or unlit?', 'unlit'),
    ('Ali saved a draft on Monday and sent it two days later. On which day did he send it?', 'Wednesday'),
    ('Bea set her bag on a bench and walked to the fountain without it. Where is the bag?', 'bench'),
    ('Ava led the race until Kim passed her just before the finish. Nobody else overtook Kim. Who won?', 'Kim'),
    ('A baker put jam in the tart and cream in the cake. The cake sold first. Which filling remained in the tart?', 'jam'),
    ('Theo moved from Lima to Oslo, then from Oslo to Rome. Where did he live immediately before Rome?', 'Oslo'),
    ('A glass was full. May drank all the water and put it down. Is the glass full or empty?', 'empty'),
    ('Sol took the stairs up to the roof and the elevator down. How did Sol go up?', 'stairs'),
    ('A fox chased a rabbit until the rabbit escaped into a burrow. Which animal entered the burrow?', 'rabbit'),
    ('Ned carried a drum and Liz a flute. They swapped instruments. What does Liz carry now?', 'drum'),
    ('The shop sold its last loaf before Dan arrived. No more were baked. Could Dan buy a loaf there?', 'no'),
    ('Ella planted roses outside and mint indoors. Frost killed only the outdoor plants. Which herb survived?', 'mint'),
    ('A bell rang, then a whistle sounded, then a horn blew. What sounded immediately after the bell?', 'whistle'),
    ('Vic missed the ferry but caught the next one. Did Vic eventually board a ferry?', 'yes'),
    ('Rae put a map in a trunk. Tom moved the unopened trunk from the cellar to the loft. Which room now contains the map?', 'loft'),
)


def _questions(i):
    phrase, word = _COMPLETIONS[i]
    yield 'natural_language_completion', f'Fill the blank in this common expression with one word: {phrase}', word
    story, answer = _NARRATIVES[i]
    yield 'narrative_consistency', f'{story} Give one word.', answer
    country, city = _CAPITALS[i].split(' ', 1)
    yield 'geography', f'Name the capital of {country} (ASCII spelling).', city
    question, answer = _SCIENCE[i].split(':')
    yield 'science', f'Give the {question}. Use plain ASCII.', answer
    a, b, c = i+13, 3+i%8, 2+i%5
    yield 'arithmetic', *(
        (f'Calculate {a} + {b} * {c}.', a+b*c),
        (f'Calculate ({a} - {c}) * {b}.', (a-c)*b),
        (f'Calculate {a*b} / {b} - {c}.', a-c),
    )[i%3]
    yield 'algebra', *(
        (f'Solve for x: {b}x + {c} = {a*b+c}.', a),
        (f'Solve for x: {a} - {b}x = {a-b*c}.', c),
        (f'Solve for x: (x + {a}) / {c} = {b}.', b*c-a),
    )[i%3]
    yield 'word_problem', *(
        (f'A shop sold {c} of its {a} boxes. Each holds {b} pens. How many pens remain?', (a-c)*b),
        (f'{a} guests need rides. Each van seats {b} guests. Minimum vans for one trip?', (a+b-1)//b),
        (f'A taxi charges ${b} plus ${c} per mile. Fare in dollars for {a} miles?', b+c*a),
    )[i%3]
    words = [_WORDS[(i+j)%33] for j in (0,7,19)]
    p, q, r = words
    yield 'logic', (f'Team {q} finished before {r} but after {p}. Which of these three finished '
                    f'{("first", "second", "last")[i%3]}? Give just the name.'), words[i%3]
    records = dict(zip(words, (a*7, a*3+1, a*5+2)))
    target = words[(i//3)%3]
    yield 'extraction', (f'Warehouse shelf numbers: {p}={records[p]}, {q}={records[q]}, {r}={records[r]}. '
                         f'Which shelf holds {target}?'), records[target]
    yield 'instruction', *(
        (f'Convert {p} to uppercase.', p.upper()),
        (f'Join {p} and {r} in that order with a hyphen.', f'{p}-{r}'),
        (f'Write the first three letters of {p} in lowercase.', p[:3]),
    )[i%3]


def cases(split: str) -> list[dict]:
    if split not in ('dev', 'test'):
        raise ValueError('split must be dev or test')
    rows = []
    for i in (range(3) if split == 'dev' else range(3, 33)):
        def add(category, prompt, budget, **fields):
            rows.append(dict(id=f'phase2-{split}-{category}-{i:02}', category=category,
                             prompt=prompt, stop=['\n'], budget=budget, **fields))

        for category, question, answer in _questions(i):
            exact = category == 'instruction' or 'symbol' in question or 'formula' in question
            add(category, question+' Answer only (numbers as digits).\nAnswer:', 12,
                answer=str(answer), exact=exact)
        task, oracle = _TASKS[i]
        tests = [dict(args=[x,y], expected=oracle(x,y)) for x,y in _INPUTS]
        spec = f'For integers 0 <= x <= 123 and 1 <= y <= 32, return {task}.'
        add('python', f'# Python. One integer expression only. {spec}\ndef f(x, y):\n    return',
            24, function='f', tests=tests)
        checks = ''.join(f'if(f({x},{y}) != ({oracle(x,y)})) return 1;\n' for x,y in _INPUTS)
        add('cpp', f'// C++17. One integer expression only, no semicolon. {spec}\n'
            'int f(int x, int y) { return', 24, test_harness='int main(){\n'+checks+'return 0; }')
    return rows


def score(case: dict, text: str) -> bool | None:
    """Score the entire continuation; None means no reliable execution verdict."""
    answer = text.strip()
    lang = case['category']
    if lang not in ('python', 'cpp'):
        expected = case['answer']
        return answer == expected if case['exact'] else answer.casefold() == expected.casefold()

    # Keep submissions inside the return expression, never accept a second statement.
    if len(answer) > 256 or not re.fullmatch(r'[a-zA-Z0-9 ()+*/%<>=!&|^~?:,\t-]+', answer):
        return False
    names = {'x', 'y', 'min', 'max', 'abs'}
    if lang == 'python':
        names.update(('if', 'else', 'and', 'or', 'not', 'int'))
    elif '//' in answer or '/*' in answer:
        return False
    else:
        names.add('std')
    if not set(re.findall('[A-Za-z]+', answer)) <= names:
        return False
    from benchmarks import capability_suite as suite
    try:
        if lang == 'python':
            result = suite._python_execution(f'def f(x,y):\n    return ({answer})\n', case)
        else:
            source = ('#include <algorithm>\n#include <cstdlib>\nusing namespace std;\n'
                      f'int f(int x,int y) {{ return ({answer}); }}\n')
            result = suite._cpp_execution(source, case, run_tests=True)
    except OSError:
        return None
    if result['status'] == 'evaluated':
        return result.get('all_passed') is True
    if result['status'] == 'execution_error':
        return False
    return None
