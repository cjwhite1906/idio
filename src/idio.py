## This file is part of the materials for the ksingiak project.
## (c) Cameron White, 2020-2024
## File name: ksingiak.py

## ============================================================

# UML Diagrams #TODO: Make this a YAML pipeline

## Post-Processing Script for UML Diagrams
## (requires `pyreverse` package: https://pylint.readthedocs.io/en/latest/pyreverse.html)
 
## Navigate to ksingiak/src/model/ directory

   # (1) ksingiak.py
   ## [jupyter]             > $ !pyreverse ksingiak.py -d ./graph -p detail 
   ## [jupyter]             > $ !pyreverse ksingiak.py -d ./graph -p overview -k 
   ## [jupyter/powershell]  > $ python utils/post-process-graph.py 
   ## [powershell]          > $ dot -Tpdf '.\graph\classes_detail_final.dot' -o '.\graph\main-detail.pdf' 
   ## [powershell]          > $ dot -Tpdf '.\graph\classes_overview_final.dot' -o '.\graph\main-overview.pdf' 
   
   # (2) utils/logic.py 
   ## [jupyter]             > $ !pyreverse utils/logic.py -d ./graph -p logic_overview -k 
   ## [jupyter/powershell]  > $ python utils/post-process-graph.py // NOT CONFIGURED YET
   ## [powershell]          > $ dot -Tpdf '.\graph\classes_logic_overview.dot' -o '.\graph\logic-overview.pdf' 

# Import Statements
from IPython.display import display, HTML
from matplotlib import font_manager
from phonetic_manipulation import phonetic_manipulation
from typing import Any, Callable, Dict, List, Iterator, Set, Tuple, Type, TypeVar, cast
from utils.tools import memoized_parameterless_method, contains_subsequence, replace_subsequences, flatten_list, get_list_depth, tuple_to_tree
from anytree import Node, RenderTree
from os import listdir, path
from utils.logic import I, VAR_SEQ, Term, Formula, Model


import utils.logic as logic
import numpy as np
import pandas as pd
import re
import copy
import json
import secrets
import string
import time
import random


# Create `phonetic_manipulation` objects
__phon__ = phonetic_manipulation('X-SAMPA')

# Syntactic Operation Basic Types and Signs
_sign = {'iso': ' ', 'agg': ' + '} ## TODO: , add {'S1': ' > '} to ksingiak extension

# Character value for the null symbol    
_NULL_ = chr(int('2205', 16))

# Random id string generation
def random_string(length=6):
    alphabet = string.ascii_letters + string.digits
    return ''.join(secrets.choice(alphabet) for _ in range(length))



# # # ===== SIGNS ===== # # #

class Sign:
    """Some meaningful stimulus, i.e. one which is meant to evoke an update on an information-state. Includes syntactic objects and characters

    Attributes:
        _id (`int`):            Unique identifier for the syntactic object.
        _qualisign (`str`):     The manner of presentation in which the sign is displayed.
        
    Methods:
        (None)
    
    """
    
    def __init__(self, qual: str = 'VERBAL'):
        """Initializes a `Sign` object.
        
        Attributes:
            _id:            The unique identifier for the `Sign` object
            _qualisign:     The quality or mode of presentation that a sign embodies
                {'VERBAL', 'WRITTEN'}, default 'WRITTEN'

        """
        self._id = random_string()
        
        self._qualisign = qual
        if qual != 'VERBAL':
            if qual in {'WRITTEN'}:
                self._qualisign = qual
            else:
                raise ValueError('Invalid type specification')
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the sign.

        Returns:
            The standard string representation of the sign.
        """
        
        return(f'<Sign> ({self._qualisign}, #{self._id})') 
        
        

class Letter(Sign):
    """A symbol representing one or more specific sounds (phonemes) in a language.

    Attributes:
        token (`str`):                      Unique lookup string to easily access a letter from the standard QWERTY keyboard.
        phonemic (`str`):                   X-SAMPA string denoting the standard phonetic pronunciation of the letter.
        upper (`str`):                      The uppercase character-form of a letter.
        lower (`str`):                      The lowercase character-form of a letter.        

        
    Methods:
        is_digraph():                       Checks if the letter is a digraph.
        is_trigraph():                      Checks if the letter is a trigraph.
        is_nonstandard():                   Checks if the letter is a non-standard character.


    """
    
    def __init__(self, token: str, phonemic: str=None, upper: str=None, lower: str=None):
        """Initializes a `Letter` object.

        Parameters:
            _letter_id: unique identifier for letter.
            ref: lookup string for the letter
            upper: XSAMPA representation of the phoneme.
            descr: phonetic pronunciation description of the sound.
        """
        super().__init__()
        
        self.token = token
        self.phonemic = phonemic
        
        if upper: ## (certain letters in some languages only possess a lowercase form)
        
            self.unicode_seq_upper = upper.split(',') if isinstance(upper, str) else []
            self.unicode_seq_lower = lower.split(',')
            
            if isinstance(upper, str):
                self.upper = ''.join([chr(int(u, 16)) for u in self.unicode_seq_upper])
            else: 
                self.upper = '' 
        
        else:
            self.upper = token.upper()
            
        
        self.lower = ''.join([chr(int(u, 16)) for u in self.unicode_seq_lower]) if lower else token.lower()
             
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the letter.

        Returns:
            The standard string representation of the letter.
        """
        
        return(f'{self.upper} {self.lower}')
        
    def is_digraph(self) -> bool:
        """Checks if the letter is a digraph.

        Returns:
            ``True`` if the letter is a digraph, ``False`` otherwise.
        """   
        return(len(self.unicode_seq_lower)==2)
    
    def is_trigraph(self) -> bool:
        """Checks if the letter is a trigraph.

        Returns:
            ``True`` if the letter is a trigraph, ``False`` otherwise.
        """   
        return(len(self.unicode_seq_lower)==3)
        
    def is_nonstandard(self) -> bool:
        """Checks if the letter is a non-standard character, i.e. one such that the lowercase letter form is not the same as its reference string ('å', 'ø', 'ъ', 'ы', 'ь', 'kʼ', 'qʼ', 'tʼ', 'pʼ', 'chʼ').

        Returns:
            ``True`` if the letter is a non-standard character, ``False`` otherwise.
        """   
        return(self.lower != self.ref) 
        
OrthographicSequence = Tuple[Letter]  



# # # ===== PHONOLOGY ===== # # #

class Phoneme:
    """The vocal conveyor of a single unit of qualitative-semantic meaning, affording the speakers of a language a 
    certain use-value in context.

    Attributes:
        xsampa (`str`):     Extended Speech Assessment Methods Phonetic Alphabet (X-SAMPA) representation of the phoneme.
    
    Methods:
        to_IPA():           Returns the IPA symbol for a phoneme as a string.
        is_consonant():     Checks if the phoneme is a consonant.
        is_vowel():         Checks if the phoneme is a vowel.

    """
    
    def __init__(self, xsampa: str):
        """Initializes a `Phoneme` object.

        Parameters:
            xsampa: XSAMPA representation of the phoneme.
        """
        self.xsampa = xsampa
        
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the phoneme.

        Returns:
            The standard string representation of the phoneme.
        """
        
        return(f'<Phoneme> /{self.to_IPA()}/')
    
    def to_IPA(self) -> str:
        """Function to return the IPA symbol for a phoneme as a string.

        Returns:
            A string representing the IPA symbol for a phoneme.
        """
        if self.xsampa == '_j':
            ipa = __phon__.to_IPA('z' + self.xsampa)[-1] # workaround to get only the '_j' superscript. phonetic_manipulation package seems to have an issue with this. The letter z is not used in ksingiak.

        else:
            ipa = __phon__.to_IPA(self.xsampa)
    
        return(ipa)
        
    def is_consonant(self) -> bool:
        """Checks if the phoneme is a consonant.

        Returns:
            ``True`` if the given string is a consonant, ``False`` otherwise.
        """   
        return(self.to_IPA() in __phon__.consonants)
        
    def is_vowel(self) -> bool:
        """Checks if the phoneme is a vowel.

        Returns:
            ``True`` if the given string is a vowel, ``False`` otherwise.
        """   
        return(self.to_IPA() in __phon__.vowels)
        
Utterance = List[Phoneme]    
PhonemicInventory = Dict[str, Phoneme]






class Phonology:
    """The system derived fom the standardized set of letters or symbols used to write a language.

    Attributes:
        _data_ (`pd.DataFrame`):            The phonological inventory datastructure.
        phonemes (`dict[str: Phoneme]`):    The set containing all `Phoneme` objects used in the language.
    
    Methods:
        get():                              Return the member of the phonemic inventory associated with a given X-SAMPA code.
        show():                             Display the tabular representation of the phonemic inventory.
        sound():                            Produce an `Utterance` from a `Letter`
        
    """
    
    def __init__(self, data: pd.DataFrame):
        """Initializes a `Phonology` object from a phonemic inventory dataset.

        Parameters:
            data: the dataset of all phonemes used in the language.
        """
        self._data_ = data
        
        # Create the inventory of `Phoneme` objects, each being accessible by its X-SAMPA code
        self.phonemes: PhonemicInventory = {}
        for key, row in self._data_.iterrows():
            _id, _xsampa, _descr = row.values
            p = Phoneme(_id, _xsampa, _descr)
            self.phonemes[_xsampa] = p
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Gives string representation of the phonemic inventory.

        Returns:
            The standard string representation of the phonemic inventory.
        """
        
        return(f"<Phonology object containing {len(self.phonemes)} Phoneme objects>")
        
    def get(self, code: str):
        """Return the member of the phonemic inventory associated with a given X-SAMPA code.
        
        Returns:
            The `Phoneme` object associated with a given X-SAMPA code passed as a string.
        """
        
        try:
            return(self.phonemes.get(code))
        except:
            raise KeyError("Value passed does not correspond to a phoneme recognized in this language.")
    
    #TODO: Make this prettier, include IPA representations, maybe separate vowels/consonants, include descriptions.
    def show(self):
        """Display the tabular representation of the phonemic inventory.
        """
        
        display(self._data_)
       
    
        
       
 
SymbolicInventory = Dict[str, Sign]        

class Alphabet:
    """The working inventory of sounds pronounceable by speakers of a language.

    Attributes:
        data (`pd.DataFrame`):      The phonological inventory datastructure
        letters (`dict[Letter]`):   The set containing all `Letter` objects used in the language
    
    Methods:
        get():                      Look up a letter of the alphabet based on its reference string.
        show():                     Display the tabular representation of the phonemic inventory.
        spell():                    Return the spelling of some given input, either as a string or list of `Letter` objects.
        
    """
    
    def __init__(self, data: pd.DataFrame):
        """Initializes an `Alphabet` from an orthographic dataset.

        Parameters:
            data: the dataset of all phonemes used in the language.
        """
        self._data_ = data
        
        # Create the inventory of `Phoneme` objects, each being accessible by its X-SAMPA code
        self.letters: SymbolicInventory = {}
        for key, row in self._data_.iterrows():
            _id, _ref, _sound, _upper, _lower = row.values
            l = Letter(_id, _ref, _sound, _upper, _lower)
            self.letters[_ref] = l
            self._data_.loc[key, 'LetterObject'] = l
        
        # Reorder data structure columns 
        cols = ['_letterDID', 'LetterName', 'SoundXSAMPA', 'UpperCaseUnicode',
       'LowerCaseUnicode', 'LetterObject']
        self._data_ = self._data_[cols]
            
    def get(self, ref) -> Letter:
        """Gets the letter designated by a given reference string.

        Returns:
            The `Letter` object associated with a given reference (lookup) string.
        """
        return(self.letters[ref])
        
    def show(self):
        """Display the tabular representation of the phonemic inventory.
        """
        
        # TODO: Modify this to show a tab-spaced text block with IPA symbols using individual `Phoneme` objects. 
        # For now, just make sure we can read the data correctly
        display(self._data_)
    
    
    #TODO: Build out logic for `Word` input.
    def spell(self, _input, casing='lower', fmt='str'):
        """
        Spells out a `Morpheme`, `Lexeme` or `Word` object, given a specified alphabet and casing type.
        **Note: We take the Python string type as basic within the framework of this model.

        Parameters:
            _input: `Word`, `Lexeme` or `Morpheme` object t be spelled out
            casing: {'lower', 'upper', 'title'}, default 'lower'
            fmt: {'str', 'Letter'}, default 'str'
            
        Returns:
            A representation of the morpheme using the specified alphabet.
        """
        
        if isinstance(_input, Morpheme):
            # Preprocess _input_content string (capture digraphs)
            content = _input._input_content
            _DIGRAPHS_ = [f'{l.lower}(?!ʼ)' for l in self.letters.values() if l.is_digraph()]
            _TRIGRAPHS_ = [l.lower for l in self.letters.values() if l.is_trigraph()]
            _NONSTANDARD_ = [l.lower for l in self.letters.values() if l.is_nonstandard()]
            
            ## ----- DEBUGGING
            ## print(_TRIGRAPHS_+_DIGRAPHS_)
            
            found_multichar = []
            for substring in (_TRIGRAPHS_+_DIGRAPHS_):
                if re.search(substring, content):
                    s = re.search(substring, content).group()
                    found_multichar.append(s)
                    content = re.sub(s,'_'+s+'_', content) # insert '_' char around all digraphs, ex: 'sjø' -> '_sj_ø'
            
            ## ----- DEBUGGING
            ## print(found_multichar)
            ## print(content)
                
            # Split _input_content string into individual substrings specifying `Letter` object references
            letter_refs = [r for r in content.split('_') if len(r) > 0] # split the string by the '_' character and drop any empty strings, ex: '_sj_ø' -> ['sj', 'ø']
            letter_refs = [j for sub in [list(r) if not r in found_multichar else [r] for r in letter_refs] for j in sub] # split all list elements into individual characters, except digraphs, ex: ['ng', 'ai'] -> ['ng', 'a', 'i']
            letter_refs = [r if not r in _NONSTANDARD_ else [a.ref for a in self.letters.values() if a.lower == r][0] for r in letter_refs] # if a non-standard character, search the alphabet for the reference key corresponding to it, and sub it in here, ex: ['sj', 'ø'] -> ['sj', 'o/']
            
            # Create `Letter` objects 
            # *Exception for the null suffix (empty set character U+2205)
            letters = [self.get(r) if r != _NULL_ else _NULL_ for r in letter_refs]
            
            if fmt == 'str':
            
                # Return a string of the appropriate case form of each letter object according to the casing specified
                # *Exception for the null suffix (empty set character U+2205)
                # TODO: Implement casing logic
                return(''.join([l.lower for l in letters if l != _NULL_]))
            
            elif fmt == 'Letter':
                
                return(letters)
                
            else:
                raise KeyError(f"Unsupported output format: <{fmt}>") 
        
        elif isinstance(_input, Lexeme):
            return(''.join([self.spell(m) for m in _input.morphemes]))
            
        elif isinstance(_input, Word):
            return('###')
        
        else:
            raise TypeError("Unsupported type") 





# ===== MORPHOLOGY

## TODO: Has a sequence (list) of Phoneme objects
## TODO: Has a Semantic-Conceptual Framework category
## TODO: Has a gloss
## TODO: Has a unique id _morphemeDID
## TODO: Has a usage description in a meta-language (EN)
## TODO: Has an orthographical representation in the ksingiak alphabet
## TODO: Has a set of HuggingFace or other similar NLP model tokens involving similar English words
## TODO: Has a concept-spatial vector representation
class Morpheme():
    """The conveyor of a single unit of qualitative-semantic meaning, affording the speakers of a language a certain use-value in context. This is the base class of all ksingiak morphemes, which are either `OntologicalPrimitive`, `DialecticPrimitive`, or `FunctionalTag` objects.

    Attributes:
        sign(`object`):                     Sign or otherwise String representation of the written or spoken form of the morpheme.
        gloss(`str`):                       Gloss string representing the morpheme.
        morphological_class (`str`):        Semantic-Conceptual Framework class pertaining to the morpheme.
        morphological_class_id (`int`):     Id number of the morphological class.
        function(Tuple[`Abstract`]):        Semantic use-value of a morpheme acquired in context.
        features(`str`):                    Syntactic features associated with the morpheme.
        
    Methods:
        is_personal_pronoun():              Checks if morpheme is a personal pronoun or not.
    
    """
    
    def __init__(self, gloss: str, sign: object, features: tuple=tuple()):
        """Initializes a `Morpheme` object.

        Parameters:
            gloss:      Read in directly from morphological datasets.
            sign:       Sign or sequence of signs asociated with the morpheme (Letter, OrthographicSequence, ...)
            features:   Syntactic features associated with the morpheme
        """
        # super().__init__()
        self._id = id
        self.sign = sign
        self.gloss = gloss
        
        self.morphological_class = None
        self.morphological_class_id = 0
        self.function = None
        
        self.features = tuple(features.split(', ')) if isinstance(features, str) else tuple()
        
    # def is_personal_pronoun(self):
        # """Checks if morpheme is a personal pronoun or not.

        # Returns:
            # `True` if `Morpheme` object is a personal pronoun, else returns `False`.
        # """
        # if isinstance(self, OntologicalPrimitive) and re.search(_PRONOUN_GLOSS_, self.gloss):
            # return(True)
        # else:
            # return(False)
        
  

MorphemicSequence = Tuple[Morpheme]  
MorphologicalInventory = Dict[str, Morpheme]
        
class Morphology:
    """The system derived from the working inventory of morphemes considered as permissible components of words by speakers of a language. By default, assumes we are building a model of the ksingiak morphological system, which aligns with the ksingiak Semantic-Conceptual Framework.

    Attributes:
        _data_ (`pd.DataFrame`):                The phonological inventory datastructure.
        morphemes (`dict[str: Phoneme]`):       The set containing all `Phoneme` objects used in the language.
        
        # TODO: DROP
        morphosemantics (`pd.DataFrame`):       Data structurecontaining the logic-functional content of all individual morphemes.
    
    Methods:
        get():              Return the member of the phonemic inventory associated with a given gloss string.
        show():             Display the tabular representation of the morphological inventory.
        
    """
    
    def __init__(self):
        """Initializes a `Morphology` from a group of morphological datasets. 

        Parameters:
            data: the datasets containing the data related to all morphemes used in the language. Since we are by default creating a model for the ksingiak language, the constructor is expecting `data` to contain the following keys:
                i.      'OntologicalPrimitive'
                i.i.        'DevelopmentalCognitiveDomain'
                ii.     'DialecticPrimitive'
                iii.    'FunctionalTag'
                iv.     'MorphoSemanticFunction'
        """
        
        # Initialize `_data_` as an empty dataframe. The final form of this datastructure will be built from `df_01` (Ontological Primitives), `df_02` (Dialectic Primitives), and `df_03` (Functional Tags) datasets.
        self._data_ = pd.DataFrame()
        
        
        
        # Core schema containing features and datatypes of records common to all Morpheme objects
        self._BASE_SCHEMA_ = {
            '_morphemeDID':         'int', # Unique identifier for the `Morpheme` object
            '_morphemeClassDID':    'int', # Unique identifier for the Semantic-Conceptual Framework class corresponding to the morpheme
            'MorphemeClass':        'str', # Name of the Semantic-Conceptual Framework class corresponding to the morpheme
            'Gloss':                'str', # Gloss string indicating grammatical function of the morpheme
            'MorphemeContentInput': 'str', # Object-Language representation of the morpheme
            'UsageDescription':     'str', # Meta-Language description of the morpheme's function in language-use
            'MorphemeObject':       'Morpheme' # `Morpheme` object created for the morphological inventory
        }
        
        # Create the inventory of `Morpheme` objects, each being accessible by its gloss
        self.morphemes: MorphologicalInventory = {}
        
        
        

    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Gives string representation of the morphological inventory.

        Returns:
            The standard string representation of the morphological inventory.
        """
        
        return(f"<Morphology object containing {len(self.morphemes)} Morpheme objects>")
        
    def get(self, code: str):
        """Return the member of the phonemic inventory associated with a given gloss string.
        
        Returns:
            The `Morpheme` object associated with a given gloss passed as a string.
        """
        
        # Special case for lookup value of null-suffix
        code = _NULL_ if code == '0' else code
            
        try:
            return(self.morphemes.get(code))
        except:
            raise KeyError("Value passed does not correspond to a morpheme used in this language.")
    
    #TODO: Make this prettier, include IPA representations, maybe separate charts for ontological primitives, dialectic primitives, and functional tags.
    def show(self):
        """Display the tabular representation of the morphological inventory.
        """
        display(self._data_)
        
        
    
    #TODO: Expand and make recursive to accept `Sentence` objects?
    def analyze(self, _input) -> MorphemicSequence:
        """The understood morphological sequence of a word.
        
        Returns:
            The sunderstood morphological sequence of a word as a morhological construct consisting of a sequence of exactly 1 `Morpheme` object.
            
        """
        if isinstance(_input, Word):
            output : MorphemicSequence = [self.get(g) for g in _input.gloss.split('-')] 
            
            return(output)
            
        else:
            raise TypeError("Unsupported type") 
        



  
       
## TODO: Function to look up a word based on a string.
## TODO: Function to guess a word based on an approximate meta-language (EN) string.
## TODO: Function to show a 3D approximation of the concept-spatial representation of all words.
## TODO: Text-to-speech module using IPA input

## TODO: Build out logic to recognize variations in functional tags on null-suffix-form lexemes as derivations of these lexemes. Maybe as DerivationalFormLexeme is-a Lexeme ? Maybe give RootFormLexeme as well.
class Lexeme():
    """The standard unit of lexical meaning in a language. The base form producing a set of variant word-forms via the application of various morphological inflections.

    Attributes:
        _id (`int`):                            Unique identifier for the lexeme.
        exp (`str`):                            Standard logical expression to be interpreted by an `Idiolect`.
        gloss (`str`):                          Gloss string describing the morphological sequence of the lexeme.
        description (`str`):                    Verbal usage description of the lexeme.
        morphemes(`MorphemicSequence`):    Sequence of morphemes constituting the lexeme.
        features(`tuple`):                      Syntactic features of the lexeme.
        formula(Tuple[`Abstract`]):            Lexico-semantic function associated with the lexeme.
        
    Methods:
        (None)
    
    """
    
    def __init__(self, id: int, gloss: str, features: str, formula: str, descr: str):
        """Initializes a `Lexeme` object.

        Parameters:
            id, gloss, exp, descr: Read in directly from lexicon dataset.
            morpho: the morphological system used to define lexemes in terms of morphemes.
        """
        self._id = id
        self.features = tuple(features.split(', ')) if isinstance(features, str) else tuple()
        if logic.is_abstract(formula):
            self.exp = logic.Abstract(formula)
        else:
            self.exp = logic.Expression(formula)
        self.gloss = gloss.replace('0', _NULL_)
        self.description = descr

        self.morphemes = []
        
         

        if isinstance(exp, str):
            self.function = tuple([logic.Abstract(x) for x in exp.split('; ')])
        
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the lexeme.

        Returns:
            The standard string representation of the lexeme.
        """
        
        return(f'<Lexeme> `{self.gloss}` ({self.description})')    

LexicalInventory = Dict[str, Lexeme]

class Lexicon:
    """The working inventory of words considered as understood by speakers of a language.

    Attributes:
        _data_ (`pd.DataFrame`):        The lexical inventory datastructure
        lexemes (`LexicalInventory`):   The set containing all `Lexeme` objects used in the language.
    
    Methods:
        get():              Return the member of the lexical inventory associated with a given gloss string.
        
    """
    
    def __init__(self, parent, data: pd.DataFrame):
        """Initializes a `Lexicon` from a lexical dataset.

        Parameters:
            data: the dataset of all basic lexemes used in the language to produce words and sentences.
        """
        
        self.parent = parent
        
        # Keep only entries with 'IsActive' feature set to 1
        self._data_ = data[data.IsActive==1]
        self._data_.drop('IsActive', axis=1, inplace=True)
        
        # Create the inventory of `Lexeme` objects, each being accessible by its gloss
        self.lexemes: LexicalInventory = {}
        for key, row in  self._data_.iterrows():
            _id, _gloss, _features, _exp, _descr = row.values
            _gloss = _gloss.replace('0',_NULL_)
            l = Lexeme(_id, _gloss, _features, _exp, _descr)
            self.lexemes[_gloss] = l
            self._data_.loc[key, 'Content'] = parent.alphabet.spell(l)
            self._data_.loc[key, 'LexemeObject'] = l
            self._data_.loc[key, 'Gloss'] = _gloss
            
            
        
    
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Gives string representation of the lexicon.

        Returns:
            The standard string representation of the lexicon.
        """
        
        return(f"<Lexicon object containing {len(self.lexemes)} Lexeme objects>")   
        
    def get(self, code: str) -> Lexeme:
        """Return the member of the lexical inventory associated with a given gloss string.
        
        Returns:
            The `Lexeme` object associated with a given gloss passed as a string.
        """
        code = code.replace('0',_NULL_)

        try:
            return(self.lexemes.get(code))
        except:
            raise KeyError("Value passed does not correspond to a lexeme understood in this language.")         
        
        
      





##TODO: Write interpret() method to cycle through semantic rules until either a list of Word objects is obtained, or the current cycle's output is equal to the previous
class Idiolect:
    """The inherently subjective component of language which is totally determined by individual mental states, and reflects the way an individual interprets sounds and symbols of a language and constructs meaningful expressions based on their personal experiences, knowledge, and cognitive processes.

    Attributes:
        _data_ (`pd.DataFrame`):        The lexical inventory datastructure
        rules (`RuleSet`):              The ordered set containing all semantic rules used in the language.
    
    Methods:
        get():                          Return a semantic rule based on the semantic operation string
    """
    
    def __init__(self, parent, data: pd.DataFrame):
        """Initializes an `Idiolect` from a semantic rule dataset.

        Parameters:
            _data_: the dataset of all basic lexemes used in the language to produce words and sentences.
        """
        self.parent = parent
        self._data_ = data
               
        # Create the ordered set of `SemanticRule` objects
        self.rules = {} 
        for key, row in  self._data_.iterrows():
            _id, _operation = row.values
            F = SemanticRule(_id, _operation)
            self._data_.loc[key, 'SemanticRuleObject'] = F
            self.rules[_operation] = F
            
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Gives string representation of the idiolect.

        Returns:
            The standard string representation of the idiolect.
        """
        
        return(f"<Idiolect object knowing {len(self.rules)} SemanticRule objects>")   
     
    def get(self, code: str):
        """Return the semantic rule associated with a given formula.
        
        Returns:
            The `SemanticRule` object associated with a given formula passed as a string.
        """
        
        try:
            return(self.rules.get(code))
        except:
            raise KeyError("Value passed does not correspond to a semantic rule recognized in this language.")
            



# # # ===== SYNTAX ===== # # #

class SyntacticFeature():
    """A distinguishing feature of a syntactic object, corresponding to its role as a constituent in a syntactic tree structure.

    Attributes:
        tag:            Short designator of the feature
        descriptor:     Full description of the usage
    """   
    
    def __init__(self, tag: str, descriptor: str=None):
        """Initializes a `SyntacticFeature` object.

        Parameters: (same as class attributes)
        """
        
        self.tag = tag
        self.descriptor = descriptor
    
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the syntactic feature.

        Returns:
            The standard string representation of the syntactic feature.
        """
        
        return(f'<SyntacticFeature> {self.tag}: {self.descriptor}') 

    def __eq__(self, other):
        if isinstance(other, SyntacticFeature):
            return (self.tag == other.tag and self.descriptor == other.descriptor)
        return False
        
    def __hash__(self):
        return hash(self.tag)

SyntacticFeatureSet = Set[SyntacticFeature] 

class SyntaxObject(Sign):
    """A sign which is understood to play a role in some syntactic schema. This includes `Morpheme`, `Lexeme`, `Word`, and `Sentence` objects. This framework, which considers the constituents of words as taking part in the same mechanism as the constituents of sentences, tends away from the lexicalist hypothesis of Chomsky (1970). 

    Attributes:
        _id (`int`):                                                Unique identifier for the syntactic object.
        constituents (`SyntacticChain`, `SyntaxObject` or None)     The content of the syntactic object when it serves as a 
                                                                    container for constituent syntactic objects, i.e. what is either supplied by the speaker or understood by a listener as a means of communication
        features (`tuple`):                                         Syntactic features pertaining to the object.
        
    Methods:
        (None)
    
    """
    
    def __init__(self, constituents: object=None, features: SyntacticFeatureSet=set()):
        """Initializes a `SyntaxObject`.

        Parameters:
            syntactic_class: Syntactic Class to which the object belongs
        """
        super().__init__()
        self._id = random_string()
        self.constituents = constituents
        self.features = features
            
        
            
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the lexeme.

        Returns:
            The standard string representation of the lexeme.
        """
        
        return(f'<SyntaxObject> s = ({", ".join([c.token for c in self.constituents])}), K = {{{self.features.tag}}}  (#{self._id})')  

SyntacticChain = List[SyntaxObject] 

 
## TODO: Made up of a set of Morpheme objects
## TODO: Has a pronunciation cnsisting of a Phoneme sequence derived from the Phonemes of the individual Morpheme objects
## TODO: Has an approximate translation in a meta-language (EN)
## TODO: Method to print as string, options to show gloss, pronunciation, and-or translation
## TODO: Has logical content expressible in nth-order predicate logic. Method to translate this to MQSA.
## TODO: Has a concept-spatial vector representation derived from its constituent Morpheme objects.
class Word(SyntaxObject):
    """The conveyor of a single unit of qualitative-semantic meaning, affording the speakers of a language a certain use-value in context. 
    **Note: `Word` objects do not have their own unique identifier, as two separate signs consisting of the same morphemes are understood to constitute the same word. The gloss string is thus understood to be the unique identifier for a word.

    Attributes:
        gloss (`str`):                          Gloss string indicating the constituent morphemes of the word.
        morphemes (`MorphemicSequence`):        Sequence of morphemes constituting the word.
        features (`SyntacticFeatureSet`):       Syntactic features associated with the word.
    """
    
    def __init__(self, token: str, phonemes: Utterance=None, morphemes: SyntacticChain=None, features: SyntacticFeatureSet=set(), semantics: str=None):
        """Initializes a `Word` object from a gloss string or SyntacticChain.

        Parameters:
            morphemes: The SyntacticChain containing all morphemes and lexemes used to construct a word.
        """
        super().__init__()
        
        self.token = token
        self.phonemes = phonemes
            
        if is_morphemic_sequence(morphemes):
            self.gloss = '-'.join(s.gloss for s in morphemes)
            self.morphemes: MorphemicSequence = morphemes
        else:
            raise ValueError('Input contains invalid syntactic objects.')
        
        
        # TODO: Follow syntactic rules to assign features from constituent syntactic objects
        ## syntactic features (empty by default)
        self.features = features
        
        ## semantic meaning (identity-function by default)
        symbolic, logical = parse_semantic_formula(semantics)
        self.semantic_exp = symbolic
        self.semantic_logic = logical
        
            
    def __repr__(self) -> str:
        """Gives string representation of the word.

        Returns:
            The standard string representation of the word.
        """
        
        return(f"<Word> {self.token}: /{self.transcribe()}/ (`{self.gloss}`)") 
        
    def transcribe(self, system='IPA') -> str:
        """The standard phonetic transcription of the Word.
        
        Returns:
            The standard transcription string from the sequence of `Phoneme` objects associated with the standard pronunciation of a `Word`.
            
        """
        if system == 'XSAMPA':
            return ''.join([p.xsampa for p in self.phonemes])
        elif system == 'IPA':
            return ''.join([p.to_IPA() for p in self.phonemes])
        else:
            raise ValueError(f"Unsupported transcription system specified: {system}")
        

## TODO: Associate this with a syntax tree
class PhraseStructure(SyntaxObject):
    """An idealized structure containing the hierarchichally ordered syntactic elements of a sentence.
    ---
    See Chomsky, 1957 p. 26--33.

    Attributes:
        _id (`str`):                            Unique identifier for the lexeme.
        chain (`SyntacticChain`):               Ordered sequence of syntactic objects making up the Phrase Structure
        features (`tuple`):                     Syntactic feature(s) pertaining to the structure
        struct (`dict`)                        Hierarchically-ordered structure of syntactic objects
    """
    
    def __init__(self, s1: SyntaxObject, s2: SyntaxObject, head_features: SyntacticFeatureSet, syntactic_operation: str):
        self._id = random_string()
        self.chain: SyntacticChain = (s1, s2)
        self.features: SyntacticFeatureSet = head_features
        
        S = SyntaxObject(constituents=self.compose(s1, s2, features=head_features, operation=syntactic_operation), features=head_features)
        
        self.strata = {
            'constituents': (S, s1, s2),
            'features':     (head_features, s1.features, s2.features)
        }
        
    
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the Phrase Structure.

        Returns:
            The standard string representation of the Phrase Structure.
        """
        
        return(f'<PhraseStructure> {{{self.features.tag}}}  (#{self._id})') 
        
        
    def compose(self, s1: SyntaxObject, s2: SyntaxObject, features: str, operation: str):
        """
        `operation` types
            'iso':  Isolative Addition
            'agg':  Agglutination
        """
        
        ## `Morpheme` + `Morpheme` -> `Word`
        if operation == 'agg':
            
            result = Word(
                token = s1.sign.token + s2.sign.token, 
                phonemes = s1.sign.phonemes + s2.sign.phonemes, 
                morphemes = (s1, s2), 
                features = features
            )
            
        ## TODO: move to ksingiak.py
        # elif operation == 'S1':
            # pass
            
        ## `Word` `Word` -> (`Word`, `Word`)
        elif operation == 'iso':
            return (s1, s2)
            
        else:    
            pass
        
        # Check on Semantic-Conceptual Framework Rule #0
        # [`OntologicalPrimitive`, `DialecticPrimitive` * n , `FunctionalTag`] -> `Word`
        if isinstance(result, list) and \
        (result[0].morphological_class_id == 1 \
        and {m.morphological_class_id for m in result[1:-1]} == {2} \
        and result[-1].morphological_class_id == 3):
            # print(result, features)
            return Word(result, features=features)
        
        
    def show_tree(self, level='constituents'):
        """
        Show Tree structure
        
        """
        
        nested_tuple = self.strata[level]
        
        # Build the tree
        root = Node(nested_tuple[0])
        for child in nested_tuple[1:]:
            tuple_to_tree(child, parent=root)

        # Render the tree structure
        for pre, fill, node in RenderTree(root):
            print(f"{pre}{node.name}")
           

 
## TODO: Has a truth-valuation in a Dynamic Semantic Model
## TODO: Has a PhraseStructure 
## TODO: Has a logical formula     
class Sentence(SyntaxObject):
    """A sign conveying a complete thought in a given language.

    Attributes:
        _id (`str`):        Unique ID
        syntactic_chain:    Linear sequence of syntactic objects
        phrase_structure:   Tree-structure showing syntactic relations in sentence
    """
    
    def __init__(self, input: object=None, interpret_structure: bool=False):
        
        super().__init__()
        
        ## From `SyntacticChain` object
        if is_syntactic_chain(input):
            self.syntactic_chain: SyntacticChain = input
            
            if not interpret_structure:
                self.phrase_structure = None
            else:
                ## TODO: Procedure to interpret phrase structure
                pass
            
            
        ## TODO: From `PhraseStructure` object
        elif isinstance(input, PhraseStructure):
            pass
            
        else:
            raise ValueError("Unsupported input type.")
            

    def __repr__(self) -> str:
        """Gives string representation of the word.

        Returns:
            The standard string representation of the word.
        """
        
        return(f"<Sentence>  (#{self._id})")
       
 
 

 
# # # ===== UPDATE SEMANTICS ===== # # #

## TODO: Identity function
class Rule:
    """The application of a functional operation insofar as it may become general under certain conditions.

    Attributes:
        (Completely dependent upon Syntactic/Semantic designation)
    
    Methods:
        apply():    Lambda function designating the rule operation.
    """
    
    apply = lambda self, x: I(x) # by default, applies the identity operation
    
    def __init__(self):
        pass
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the identity rule (I).

        Returns:
            The standard string representation of the identity rule.
        """
        
        return(f'<Rule> (0) I := \lambda x . x') 
        

class InvalidSequenceLengthError(Exception):
    pass

    
class SemanticRule(Rule):
    """A mapping from some carrying-out of a syntactic operation (alpha) upon a symbolic expression representable by a sign or signs allowable in the language to a semantic operation (beta) defined by the context-dependent interpretation of alpha upon some expression of qualitative-semantic meaning, and thereby effecting an update on an information-state.

    Attributes:
        tag (`str`):                    Unique identifier for the rule.
        formula (`str`):                Specifies the order of application of the logic-functional operation to be carried out.
        
    Methods:
        apply():                        Applies the rule upon some specified inputs.
    """
    
    def __init__(self, tag: str, expression: str):
        """Initializes a `SemanticRule` object from specified input parameters.

        Parameters:
            tag:        Code specifying the shorthand name of the rule
            formula:    {'f1 f2', 'f2 f1'}, default 'f1 f2', this is the order in which the logical functions associated with the individual elements are applied, one upon the other, with respect to the order in which they appear syntactically within the phrase
        """
        self.tag = tag
        self.exp = expression
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the semantic rule.

        Returns:
            The standard string representation of the semantic rule.
        """
        
        return(f"<SemanticRule> {logic.convert_greeks(self.exp.replace(': ',' . ').replace('lambda ', 'lambda'))}")

    def apply(self, seq: SyntacticChain):
        """Performs the semantic manifestation of the merge-operation

        Returns:
            A python object corresponding to the resultant logical expression.
        """
           
        ## primitive semantic rules
        G0 = lambda x: lambda y: lambda z: x(y)(z)
        G1 = lambda x: lambda y: lambda z: x(z)(y)
        
        if len(seq) == 2:
            a, b = seq
        else:
            raise InvalidSequenceLengthError("Must specify a sequence of length 2")
               
        return eval(self.exp)(a.semantic_logic)(b.semantic_logic)



       


## TODO: merge() = S1 S2 --> S3 (Understands juxtapose() versus agglutinate() depending on 'A B -> C' versus 'A + B -> C'. Also reads and understands specific morphological/lexical class based on content in square brackets, i.e. 'A[P]' means 'A such that A is a pronoun'
class SyntaxRule(Rule):
    """Syntax describes the set of syntactic rules which operate on idealized syntactic objects and recursively generate a Phrase Structure corresponding to a grammatically correct sentence. The (more-or-less) objective component of language which is conditioned by common convention and mutual intelligibility.
    
    A syntactic rule is a rule of the form psi : omega, where psi and omega are symbolic expressions, and the interpretation of a rule is the following: whenever psi occurs as a substring of any given expression, that occurrence may be replaced by omega to yield a new expression.

    Attributes:
        tag (`str`):                        Short code for the rule.
        head (`tuple`):                     The syntactic feature(s) of the head in the application of the syntactic rule.
        constituents (list[`tuple`]):       The syntactic feature(s) of the constituents in the application of the syntactic rule.
        operation (`str`):                  The form taken on by the merge operation in the application of the syntactic rule.
        
    Methods:
        merge():                        Applies the syntactic rule upon its constituents.
    """

    def __init__(self, tag: str, formula: str, constituents: tuple, head: SyntacticFeature, operation: str):
        """Initializes a `SyntaxRule` object from specified input parameters.

        Parameters:
            tag:        Code specifying the shorthand name of the rule
            formula:    specifies the syntactic operation in terms of lexical classes
                '+' (plus):     specifies an agglutination operation
                ' ' (space):    specifies an isolative addition operation
        """
        self.tag = tag
        self.operation = operation
        self.constituents = constituents
        self.head = head
        
       
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the semantic rule.

        Returns:
            The standard string representation of the semantic rule.
        """
        
        a = self.constituents[0].tag
        b = self.constituents[1].tag
        
        if isinstance(a, set): a = '{'+', '.join(a)+'}'
        if isinstance(b, set): b = '{'+', '.join(b)+'}'
        
        return(f"<SyntaxRule> {{{a}}}{_sign[self.operation]}{{{b}}} {chr(int('2192', 16))} {self.head.tag}")


    # F := ^alpha ^beta . MERGE(alpha, beta)
    def apply(self, seq: SyntacticChain): 
        """Performs the syntactic manifestation of the merge-operation

        Returns:
            A Phrase Structure.
        """
        
        if len(seq) == 2:
            s1, s2 = seq
        else:
            raise InvalidSequenceLengthError("Must specify a sequence of length 2")
        
        a = s1.features
        b = s2.features
        
        xi_1 = {self.constituents[0]}
        xi_2 = {self.constituents[1]}
        
        ## check that the pair of syntactic objects meets the rule criteria
        if len(set(s1.features).intersection(xi_1)) > 0 and len(set(s2.features).intersection(xi_2)) > 0:
            
            ## TODO: account for syntactic rules with multi-feature constituents (?)
            return PhraseStructure(s1, s2, self.head, self.operation)
            
        else:
            raise ValueError("Constituents do not match the syntactic features necessary to apply this rule!")
        

class GrammarRule(Rule):
    def __init__(self, tag: str, F: SyntaxRule, G: SemanticRule):
        self.tag = id
        self.syntactic_rule = F
        self.semantic_rule = G
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the semantic rule.

        Returns:
            The standard string representation of the semantic rule.
        """
        return(f'<GrammarRule> ({self.syntactic_rule.__repr__()}  :  {self.semantic_rule.__repr__()})')
    
    # F : G
    def apply(self, seq: SyntacticChain): 
        """Carries out both aspects of the linguistic merge-operation.

        Returns:
            A syntactic phrase structure and logical expression.
        """
        return self.syntactic_rule.apply(seq), self.semantic_rule.apply(seq)
        
        
        
## TODO: analyze() - takes 
##   i) a MorphemicSequence of `Morpheme` objects --> `Word`, or
##   ii) a list of `Word` objects --> `Sentence`
## TODO  is_valid(Utterance) i.e. obeys phonotactics
## TODO: is_word(Utterance)

## RuleSet = List[Tuple[Rule, Rule]] 
     
class Language:
    """Models the apparatus by which a language is materialized, wherein a set of conventions are adopted concerning the function of a finite set of syntactic rules and semantic rules, together associating the operations involving some particular set of signs with the logical characterization of updates on information-states within a dynamic update-semantic system.

    Attributes:
        struct (`dict`): The key-value structure containing all of the linguistic-analytic data that define a language. These are understood to contain, at a minimum, the following entries:
            alphabet:       The system of all symbols used to write the language.
            grammar:        The pairing of syntactic rules and semantic rules constituting the use of the language.
            lexicon:        The lexical inventory setting up the words and morphemes used in the language.
            phonology:      The system of all sounds used in the language.
            syntax:         The system of syntactic rules of the language.
            
        _fmt_string (`str`): Formatting string used for HTML output.
        
    Methods:
        decode_gloss():         Produce a `MorphemicSequence`, `SyntacticChain`, `Word`, or `Sentence` from a gloss string.
        display():              Show some linguistic analytic data as a table.
        get_leipzig_items():    Returns the lines of the Leipzig gloss of a `Morpheme` with proper hyphenation.
        get_leipzig():          Returns an HTML table for the standard Leipzig gloss of a `Morpheme`.
        is_valid_word():        Checks if a SyntacticChain or Utterance constitutes a grammatically-recognized word in the language.
        pronounce():            Produce an `Utterance` from a `Morpheme`, `Word`, or `Sentence`.
        read():                 Ingest a sequence of letters of the alphabet understood by the language.
        show_leipzig():         Displays an HTML rendering of the standard Leipzig gloss of the input given.
        sound_out():            Give the phonetic transcription of a letter of the alphabet of a language.
        word():                 Get a word which is understood in the language.
    """
    
    
    
    def __init__(self, struct: dict, name: str='Unnamed'):
        """Initializes a `Language` object from its supporting datasets.

        Parameters:
            struct:     Key-value structure containing all linguistic features of the model. Obtained by calling `idio.load()` 
                        and supplying the appropriate directory path.
            name:       Name of the language, i.e. 'English', 'French', etc.
            
        """
        
        # Struct Schemas       
        with open(path.dirname(path.abspath(__file__)) + "/utils/schemata.json", "r") as f:
            schema = json.load(f)
                
        # name of the language
        self.name = name
        
        # Dict to contain Struct datasets
        self.struct = struct
        

        # # Phonology
        ## post-process
        self.struct['phonology'] = self.struct['phonology'][list(schema['phonology'].keys())]
        
        # # Alphabet
        # self.alphabet = Alphabet(data=features['Alphabet']) if 'Alphabet' in features.keys() else None
        
        
        
        
        
        # Syntax (F := ^a ^b . MERGE(a,b))
        ## add SyntaxRule, SyntacticFeature columns
        for key, row in self.struct['syntax'].iterrows():
            if not row['IsPrimitive']: ## (for `SyntaxRule` entries)
                
                ## parse formula for constituent and head syntactic features
                constituent_str, head_str = row['Formula'].split(' -> ')
                
                if re.search(re.escape(_sign['agg']), constituent_str):
                    a, b = constituent_str.split(_sign['agg'])
                    syntactic_operation = 'agg'
                ## TODO: Move to ksingiak extension
                # elif re.search(re.escape(_sign['S1']), constituent_str):
                    # a, b = constituent_str.split(_sign['S1'])
                    # syntactic_operation = 's'
                elif re.search(r'(?<!,)\s', constituent_str):
                    a, b = re.split(r'(?<![,+>])\s', constituent_str)
                    syntactic_operation = 'iso'
                else:
                    raise ValueError(f"Invalid SyntaxRule formula: {row['Formula']}!")
                
                ## constituent feature designators can be sets, these are inclusive of the features that can stand in their place
                if re.search(r'\{.*\}', a): 
                    a = set(a[1:-1].split(', '))
                if re.search(r'\{.*\}', b): 
                    b = set(b[1:-1].split(', '))
                
                c = (head_str)
                
                def lookup_syntactic_feature(s):
                    return SyntacticFeature(s, self.struct['syntax'].set_index('Tag').loc[s, 'Description'])
                
                syntactic_feature_a = lookup_syntactic_feature(a)
                syntactic_feature_b = lookup_syntactic_feature(b)
                syntactic_feature_c = lookup_syntactic_feature(c)
          
                constituents = (syntactic_feature_a, syntactic_feature_b)
                head = syntactic_feature_c
        
                self.struct['syntax'].loc[key, 'SyntaxRule'] = SyntaxRule(tag=row['Tag'], 
                    formula=row['Formula'], 
                    constituents=constituents,
                    head=head,
                    operation=syntactic_operation
                )
                
            else: ## (for `SyntacticFeature` entries)
                self.struct['syntax'].loc[key, 'SyntacticFeature'] = SyntacticFeature(row['Tag'], row['Description'])
                
        ## post-process
        self.struct['syntax'] = self.struct['syntax'][list(schema['syntax'].keys())]
        
        
        # Lexicon
        ## post-process
        self.struct['lexicon'] = self.struct['lexicon'][list(schema['lexicon'].keys())]
        
        
        # Update-Semantic Program Rules (L : FF |-> GG)
        ## add SemanticRule column
        for key, row in self.struct['grammar'].iterrows():
            self.struct['grammar']['SemanticRule'] = SemanticRule(row['SemanticRuleName'], row['SemanticRuleExpression'])
        ## add SyntaxRule column
        self.struct['grammar'] = self.struct['grammar'].merge(self.struct['syntax'][['Tag','SyntaxRule']].rename(columns={'Tag':'SyntaxRuleName'}), how='left', on='SyntaxRuleName')
        ## add GrammarRule column
        ###DEBUG###
        # display(self.struct['grammar'])
        for key, row in self.struct['grammar'].iterrows():
            self.struct['grammar'].loc[key, 'GrammarRule'] = GrammarRule(row['Tag'], F=row['SyntaxRule'], G=row['SemanticRule'])
        ## post-process
        self.struct['grammar'] = self.struct['grammar'][list(schema['grammar'].keys())]
        
        
        # Formatting string for html output
        self._fmt_string = """
        <style>
            table {
                border-collapse: collapse;
            }
            th, td {
                border: none;
                text-align: left !important;
                padding: 4px;                   /* Reduced padding */
                height: 8px !important;         /* Set specific height */
                line-height: 16px !important;    /* Set line height */
                background-color: white;
                color: black;
                font-size: 12px !important; 
            }
        </style>"""
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the current language model.

        Returns:
            The standard string representation of the current language model.
        """
        
        return(f"<Language> {self.name}")
        
    
    def display(self, item: str) -> pd.DataFrame:
        """Shows the "struct" dataset of patterns/rules adopted in a language
        
        Returns:
            Dataframe containing the various elements.
            
        """
        return self.struct[item]
    
    def rule(self, id: str) -> GrammarRule:
        """Grabs a rule from the 'grammar' struct based on its lookup name, i.e. L0, L1, etc.
        
        Returns:
            `GrammarRule` object.
            
        Ex: eng.rule('L0')
            > <GrammarRule> F0 : G0
        
        """
        return self.struct['grammar'].set_index('Tag').loc[id, 'GrammarRule']
    
    
    def read(self, token: str) -> OrthographicSequence:
        """Reads a token string in as a sequence of letters.
        
        Returns:
            OrthographicSequence of `Letter` objects.
            
        """
        return tuple([Letter(char) for char in token])
    
    def word(self, token: str=None, gloss: str=None, phonemic: str=None) -> Word:
        """Instantiates a `Word` object based on the lexicon of a language, based on some input as specified in lexicon.csv, i.e.
        
            token:      String identifier for the word, i.e. its standard spelling
            gloss:      Morphological gloss following Leipzig convention
            phonemic:   Phonemic sequence of the word's pronunciation in X-SAMPA
        
        Returns:
            A unique `Word` object.
            
        Ex: eng.word('man')
            > <Word> man
        
        """
        
        phonemes: Utterance = [Phoneme(p) for p in list(self.struct['lexicon'].set_index('Token').loc[token, 'PhonemicContentXSAMPA'])]
        
        if not token:
            assert set(gloss, phonemic) != set(None)
            
            #TODO: Instructions for grabbing a word based on various inputs
            if gloss:
                pass
            elif phonemic:
                pass
            else:
                raise ValueError("Must specify some form of input.")
        
        else:
            
            is_word = True if self.struct['lexicon'].set_index('Token').loc[token, 'IsWord'] == 1 else False
            
            if is_word:
                
                ## get features
                tags = self.struct['lexicon'].set_index('Token').loc[token, 'SyntacticFeatureCodes'].split(', ')
                features = set([self.struct['syntax'].set_index('Tag').loc[t, 'SyntacticFeature'] for t in tags])
                
                ## get Morphemes from gloss strings
                gloss = self.struct['lexicon'].set_index('Token').loc[token, 'GlossMorphemic']
                ex = self.struct['lexicon'].set_index('Token').loc[token, 'GlossString']
                
                morphemic_segments = gloss.split('-')
                text_segments = ex.split('-')
                
                ## if lexicon entry is a basic word, i.e. one containing only one morphemic segment
                if len(morphemic_segments) == 1:
                    morphemes: MorphemicSequence = tuple([Morpheme(gloss=morphemic_segments[0], sign=self.read(text_segments))])
                else:
                    morphemes: MorphemicSequence = tuple([Morpheme(m, self.read(s)) for m, s in list(zip(morphemic_segments, text_segments))])
                    
                ## if lexicon entry contains a formula specifying some associated expression of semantic meaning, get this logical content as a python object
                exp = self.struct['lexicon'].set_index('Token').loc[token, 'SemanticContentExpression']
                semantics = I if pd.isna(exp) else exp
                
                return Word(token, phonemes=phonemes, morphemes=morphemes, features=features, semantics=semantics)
                
            else:
                
                raise ValueError(f"No valid word understood to have spelling '{spelling}'.")
        
    
    def sound_out(self, _input: Letter) -> Utterance:
        """The standard phonetic pronunciation of a letter as it is understood in a given Language.
        
        Returns:
            The standard pronunciation of the letter as an utterance containing a sequence of exactly 1 `Phoneme` object.
            
        """
        
        if isinstance(_input, Letter):
            xsampa = _input.xsampa
            
            if not pd.isna(_input.xsampa):
                pronunciation = self.phonemes[xsampa]
            else: # (hard sign)
                pronunciation = None
            
            output : Utterance = [pronunciation]
            
            return(output)
            
        else:
            raise TypeError("Unsupported type")

############################################################################################### FROM OLD COMBINED ksingiak.py    
     
     
    def decode_gloss(self, _input: str, level='sentences'):
        """Reads in a gloss string and creates a sequence of the linguistic objects at the specified compositional level, but does NOT generate an understanding their meaning or the relationships between them in a sentence.
        
        Parameters:
            _input: String to be read
            level: {'morphemes', 'syntactic_objects','words','syntax_elements','phrase_structures','sentences'}, default = 'sentences', Level of analysis at which the examination is desired
        
        Examples:
            ('1sg.ABS-MOTION-0', 'morphemes') 
                -> [<OntologicalPrimitive> `1sg.ABS-`,  <DialecticPrimitive> `-MOTION-`,  <FunctionalTag> `-0`]
            ('3sg.ABS-MOTION-0 human-MASCULINE-0', 'words') 
                -> [<Word> `3sg.ABS-MOTION-0`, <Word> `human-MASCULINE-0`]
            ('3sg.ABS-MOTION-0 human-MASCULINE-0', 'morphemes') 
                -> [[<OntologicalPrimitive> `3sg.ABS-`, <DialecticPrimitive> `-MOTION-`, <FunctionalTag> `-0`], 
                    [<OntologicalPrimitive> `human-`,  <DialecticPrimitive> `-MASCULINE-`,  <FunctionalTag> `-0`]]
        
        Returns:
            A SyntacticChain of `SyntaxObject` objects.
            
        """
        
        tokens = _input.split(' ') # separate tokens by spaces
        token_gloss_sequences = [w.split('-') for w in tokens]
        
        _LEXEME_MORPHOCONSTRUCTS_ = [l.morphemes for l in self.lexicon._data_.LexemeObject.values]
        _LEXEME_MORPHOCONSTRUCTS_DICT_ = {row.Gloss: row.LexemeObject.morphemes for key, row in self.lexicon._data_.iterrows()}
        
        
        
        i = 0
        morphemes = []
        for gloss_sequence in token_gloss_sequences:
        
            # within each token, create `Morpheme` objects from strings
            token_morphemes = [self.morphology.get(g) for g in gloss_sequence]
            morphemes.append(token_morphemes)
            
            # check for unrecognized gloss strings
            if None in token_morphemes:
                raise ValueError(f"Input contains unrecognized gloss strings: {', '.join(['`'+g+'`' for g in gloss_sequence if self.morphology.morphemes.get(g) == None])}")
                
            else:
                tokens[i] = token_morphemes
                
            # recognize lexemes, leave leftover morphemes
            
            found_lexemes = contains_subsequence(main_list=_LEXEME_MORPHOCONSTRUCTS_, search_list=token_morphemes)
            
            ## ----- DEBUGGING
            ## print(f">> Found Lexemes: {found_lexemes}")
            
            for morpho_construct in found_lexemes:
                
                ## ----- DEBUGGING
                ## print(f"...Checking: {morpho_construct}")
                
                
                search_lexicon_result = self.lexicon._data_[self.lexicon._data_.Gloss == '-'.join([m.gloss for m in morpho_construct])]
                replacement_lexeme = search_lexicon_result.iloc[0]['LexemeObject']
                
                ## ----- DEBUGGING
                ## display(search_lexicon_result)
                ## print(replacement_lexeme)
            
                modified_search_list = replace_subsequences(search_list=token_morphemes, subsequences=[morpho_construct], replacement=replacement_lexeme)
                token_morphemes = modified_search_list
            
            tokens[i] = token_morphemes
            i = i + 1

            ## ----- DEBUGGING
            ## print(f">> Modified search list: {modified_search_list}")
            
            
        if level == 'morphemes':
            if len(morphemes) == 1: # (if single word)
                morphemes = morphemes[0]
            return(morphemes)
        
        elif level == 'syntactic_objects':
            if len(tokens) == 1: # (if single word)
                tokens = tokens[0]
            return(tokens)
        
        else:
            pass

        
            
        # create words from syntactic objects
        words = [Word(token) for token in tokens if self.is_valid_word(token)]
        
        if level == 'words':
            return(words)
        else:
            pass
            
        
        #TODO:   
        # create syntax elements
        # create sentence
            
           
        
        return(tokens)  
    
    def get_leipzig_items(self, _input: Morpheme) -> tuple:
        """Gets the lines of the standard Leipzig gloss of a morpheme with appropriate morpheme-boundary hyphens.
        
        Parameters:
            _input: `Morpheme` object to analyze
            
        Returns:
            Returns the strings for the Object-Language, Phonetic, and Gloss lines of the Leipzig gloss
        """
        
        # Line content
        obj_lang_line = self.alphabet.spell(_input) if _input != self.morphology.get('0') else _NULL_
        phonetic_line = ''.join([p.to_IPA() for p in self.pronounce(_input)]) if _input != self.morphology.get('0') else _NULL_
        gloss_line = _input.gloss
        
        # Add morpheme-boundary hyphens to object-language and gloss lines
        if isinstance(_input, OntologicalPrimitive):
            obj_lang_line = obj_lang_line + "-"
            phonetic_line = phonetic_line + "-"
            gloss_line = apply_smallcaps(gloss_line) + "-"
        
        elif isinstance(_input, DialecticPrimitive):
            obj_lang_line = "-" + obj_lang_line + "-"
            phonetic_line = "-" + phonetic_line + "-"
            gloss_line = "-" + gloss_line + "-"
            
        else:
            obj_lang_line = "-" + obj_lang_line
            phonetic_line = "-" + phonetic_line
            gloss_line = "-" + apply_smallcaps(gloss_line)
        
        return(obj_lang_line, phonetic_line, gloss_line)
    
    
    def get_leipzig(self, _input: Morpheme) -> str:
        """Gets a rendering of the standard Leipzig gloss of a morpheme as an HTML table.
        
        Parameters:
            _input: `Morpheme` object to analyze
            
        Returns:
            Returns the HTML code for the Leipzig gloss
        """
        
        if isinstance(_input, Morpheme):
            
            # Get line content
            obj_lang_line, phonetic_line, gloss_line = self.get_leipzig_items(_input)
             
            # Display Leipzig gloss with description
            return(f"""<!DOCTYPE html>
            <html>
                <head>{self._fmt_string}</head>
                <body>
                    <table>
                        <tr>
                            <td><b>{obj_lang_line}</b></td>
                        </tr>
                        <tr>
                            <td>/{phonetic_line}/</td>
                        </tr>
                        <tr>
                            <td><code>{gloss_line}</code></td>
                        </tr></table> <!-- Keep these tags on the same line to signify end of table. -->
                </body>
            </html>
            """) 
            
            
        else:
            raise TypeError("Unsupported type. `get_leipzig()` requires an input of type `Morpheme`.")
            
    
    def show_leipzig(self, _input):
        """Displays an HTML rendering of the standard Leipzig gloss of the input given.
        
        Parameters:
            _input: `Morpheme`, `Word`, or `Sentence` object to diagram
        """
        
        # `Morpheme` objects
        if isinstance(_input, Morpheme):
            
            # Line content
            html_content = self.get_leipzig(_input)
            
            ## ----- DEBUGGING
            ## display(HTML(html_content))
            
            # Add description line to the Leipzig gloss
            description_text = _input.description
            content_with_description = html_content.replace(
                '</tr></table>',
                f'</tr><tr><td><i>{description_text}</i></td></tr></table>'
            )
            display(HTML(content_with_description)) 
            
        # `Word` objects
        elif isinstance(_input, Word):
            
            _LEIPZIG_ = {
                'obj_lang':    '*__OBJ_LANG_LINE__*',
                'phonetic':    '*__PHONETIC_LINE__*',
                'gloss':       '*__GLOSS_LINE__*',
            }
            
            base_html_content = f"""<!DOCTYPE html>
            <html>
                <head>{self._fmt_string}</head>
                <body>
                    <table>
                        <tr>{_LEIPZIG_['obj_lang']}</tr>
                        <tr>{_LEIPZIG_['phonetic']}</tr>
                        <tr>{_LEIPZIG_['gloss']}</tr>
                    </table>
                </body>
            </html>
            """

            # Break up the `Word` into its constituent `Morpheme` objects
            line_content = []
            i = 0
            for m in self.morphology.analyze(_input):
                
                # Increment morpheme position counter
                i = i + 1
                
                # Get line content
                obj_lang_line, phonetic_line, gloss_line = self.get_leipzig_items(m)
                
                # **Exception to 'x-' format for personal pronouns, converts to '-x-' format.
                if m.is_personal_pronoun() and i > 1: 
                    obj_lang_line = "-" + obj_lang_line
                    phonetic_line = "-" + phonetic_line
                    gloss_line = "-" + gloss_line
                
                line_content.append(
                    {
                        'obj_lang': f'<td><b>{obj_lang_line}</b></td>',
                        'phonetic': f'<td>{phonetic_line}</td>',
                        'gloss':    f'<td><code>{gloss_line}</code></td>' 
                    }
                )
                
            # Populate base html block table with cell content for the individual Leipzig gloss lines
            html_content = base_html_content
            for line, template in _LEIPZIG_.items():
                html_content = html_content.replace(template, ''.join([c[line] for c in line_content]))
            
            ## ----- DEBUGGING
            ## print(html_content)
            
            display(HTML(html_content)) 
            
        
        #TODO: `Sentence`
            
        else:
            raise TypeError("Unsupported type.")


class InformationState:
    """An information-state
    
    Attributes:
        _id:            Unique identifier for the information-state.
        model:          The semantic model suppkying contextual logical content to the information-state.
        time:           The moment in time at which the information-state is intuited.
        domain:         The so-called "subjective domain" of all logical entities accessible to the information-state.
        topic:          The domain of focus containing only those topic-relevant logical entities.
        propositions:   All atomic expressions asserted as true in the information-state.
        topic:          
        
    Methods:
        attend():       Place an entity or set of entities into the topic of focus.
        evaluate():     Get the correspondence truth-valuation of an expression in an information-state.
        interpret():    Get the object-domain referrent of an entity in the domain of an information-state.
        irrelevant():
        relevant():
        
        
    """
    def __init__(self, model: Model, topic: set={}):
        """Initializes an `InformationState` object from its relevant semantic model.

        Parameters:
            model:     A semantic model defined by some objective domain (or universe) of objects and interpretation-function specified by a collection of atomic property-entity inherences.
            
        """       
        
        self._id = random_string()                
        self.model = model
        
        self.domain = set(self.model.constant_interpretations.keys())
        
        # domain of focus
        self.topic = {Term(x) for x in topic}
        
        # get UTC time, formatted as 'HH:MM:SS'
        utc_time = time.gmtime()
        self.time = time.strftime("%H:%M:%S", utc_time)
        
        
    
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the current language model. Outputs the domain and propositional content, cutting off the sequence of elements past third item. Also outputs the time and unique identifier.

        Returns:
            The standard string representation of the current language model.
        """
        symbols = {obj: term for term, obj in self.model.constant_interpretations.items()}

        dom, prop = [], []
        elipses_1, elipses_2, elipses_top = '', '', ''
        etc = ', ...'
        cutoff = 3

        # preview domain
        i = 0
        for obj, term in symbols.items():
            if i < cutoff:
                dom.append(f"{term} : {obj}")
                i += 1
            elif i == cutoff:
                elipses_1 = etc
                i += 1
            else:
                break
                
        # preview topic
        if len(self.topic) > cutoff:
            top = random.sample(self.topic, cutoff)
            elipses_top = etc
        else:
            top = self.topic

        # preview propositional content
        j = 0
        for R, inherent_subset in self.model.relation_interpretations.items():
            if j < cutoff:
                for inherents in inherent_subset:
                    if j < cutoff:
                        prop.append(str(Formula(R, [Term(symbols[x]) for x in inherents])))
                        j += 1
                    elif j == cutoff:
                        elipses_2 = etc
                        j += 1
                    else:
                        break
            else:
                break
        
        for f, graph in self.model.function_interpretations.items():
            print(j)
            if j < cutoff:
                for _input, _output in graph.items():
                    if j < cutoff:
                        prop.append(str(Formula('=', [Term(f, [Term(symbols[x]) for x in _input]), Term(_output)])))
                        j += 1
                    elif j == cutoff:
                        elipses_2 = etc
                        j += 1
                    else:
                        break
            else:
                break
                
        
        return(f"<InformationState> t = {self.time}, D = {{{', '.join(dom)}{elipses_1}}}, T = {{{', '.join([str(x) for x in top])}{elipses_top}}}, {chr(int('0393', 16))} = {{{', '.join(prop)}{elipses_2}}}  (#{self._id})")
    
    
    def attend(self, topic: object):
        """Places an entity or set of entities into the topic of focus.
        """
        if isinstance(topic, str):
            topic = {topic}
        elif isinstance(topic, set):
            pass
        else:
            raise TypeError("Parameter `topic` must be a string or set of strings!")
        
        # verify that the topic specifies a set of terms already present in the domain of the information-state
        assert len(topic & self.model.constant_interpretations.keys()) > 0
        
        return InformationState(self.model, topic=({str(x) for x in self.topic} | topic))
        
    
    # TODO: Incorporate the `function_interpretations` attribute of the `logic.Model` class
    def propositions(self, focus: set=None, fmt: str='model_params') -> set:
        """Returns the propositional content of the present information-state.
        
        Parameters:
            focus:      A topic-domain used to generate only a focused subset of the total propositional content, 
                        if applicable.   
            fmt:    Desired output type
                Options:
                    'model_params'      tuple of objects specifying property-inherents and functional input-outputs, for use as 
                                        parameters of `logic.Model()` constructor.
                    'set'               python set of logical expressions
                
        """
        if focus:
            top = self.topic
            
            
            topic_constant_interpretations = {term: obj for term, obj in self.model.constant_interpretations.items() if term in {str(x) for x in top}}
            topic_obj_domain = set(self.model.universe) & {self.model.constant_interpretations[str(x)] for x in top}
            obj_symbols = {obj: term for term, obj in self.model.constant_interpretations.items() if obj in topic_obj_domain}

            topic_property_interpretations = {R: set([tuple(inherents) for inherents in inherent_subset if len(topic_obj_domain & set(inherents)) > 0]) for R, inherent_subset in self.model.relation_interpretations.items()}
            
            topic_function_interpretations = {f: set([{tuple(_input): _output} for _input, _output in graph.items() if len(topic_obj_domain & set(_input) & set(_output)) > 0]) for f, graph in self.model.function_interpretations.items()}
            
            if fmt == 'model_params':
                return topic_property_interpretations ##, topic_function_interpretations
            elif fmt == 'set':
                props = set([Formula(R, flatten_list([[Term(obj_symbols[x]) for x in inherents] for inherents in inherent_subset])) for R, inherent_subset in topic_property_interpretations.items()])
  
                # TODO: Handle topic_function_interpretations
                ## print([[(f, _input, _output) for _input, _output in graph.items()] for f, graph in topic_function_interpretations.items()])
                
                return props ## (props | funcs)
            
        else:
            return self.model.relation_interpretations ## , self.model.function_interpretations
            
    
    def evaluate(self, formula: Formula, topic_relevance: bool=False) -> bool:
        """Returns the rational truth-valuation of a logical `Formula` with respect to the present information-state.
        
        Parameters:
            topic_relevance:    If `True`, interprets the expression if and only if it is relevant to an entity in the 
                                topic-domain, else returns None. If `False`, interprets the expression in the scope of the entire domain.                            
        """
        if topic_relevance:
            # check that the formula is relevant to the topic domain
            top = self.topic
            topic_constant_interpretations = {term: obj for term, obj in self.model.constant_interpretations.items() if term in {str(x) for x in top}}
            topic_obj_domain = set(self.model.universe) & {self.model.constant_interpretations[str(x)] for x in top}
            
            # get propositional content in focus
            # TODO: incorporate `function_interpretations` here as well
            P = self.propositions(focus=top)

            # generate a new topic-model based only upon the topic-domain and propositional content in focus
            topic_model = Model(topic_obj_domain, topic_constant_interpretations, P, {})
            
            ### DEBUG ###
            ## print(topic_model)
            
            try:
                return(topic_model.evaluate_formula(formula))
                
            except AssertionError: ## i.e., if formula constants are not in the topic-model constant interpretations
                if not formula.constants().issubset(topic_model.constant_interpretations.keys()):
                    return None
                else:
                    raise RuntimeError("some other error occurred.")
        
        else:    
            return self.model.evaluate_formula(formula)

    def interpret(self, term: Term) -> bool:
        """Returns the object-domain referrent of a logical `Term` with respect to the present information-state.
        """
          
        return self.model.evaluate_term(term)

def is_utterance(_input: list) -> bool:
    """Checks whether input is an Utterance, i.e. an ordered sequence of `Phoneme` objects.
    
    Parameters:
        _input: Sequence to check

    Returns:
        `True` if input is an Utterance, `False` otherwise
    """
    return(set([isinstance(s, Phoneme) for s in _input]) == {True})
    
    
def is_syntactic_chain(_input: list) -> bool:
    """Checks whether input is a SyntacticChain, i.e. an ordered sequence of `SyntaxObject` objects.
    
    Parameters:
        _input: Sequence to check

    Returns:
        `True` if input is an Utterance, `False` otherwise
    """
    return(set([isinstance(s, SyntaxObject) for s in _input]) == {True})
    
    
def is_morphemic_sequence(_input: list) -> bool:
    """Checks whether input is an ordered sequence of `Morpheme` objects.
    
    Parameters:
        _input: Sequence to check

    Returns:
        `True` if input is an Utterance, `False` otherwise
    """
    return(set([isinstance(s, Morpheme) for s in _input]) == {True})  

def parse_semantic_formula(symbolic: str, varindex: int = 0) -> object:
    """Reads in a semantic expression string as a python object.
    
    Returns:
        A predicate-logical `Term` if the expression string encodes a logical constant
        A python lambda-function if the expression string encodes a lambda-abstract
    """
    if not symbolic:
        return 'lambda x: x', I
    
    if re.search('__var__', symbolic):
        symbolic = symbolic.replace('__var__', VAR_SEQ[varindex])
        
    logical = eval(symbolic)
        
    return symbolic, logical
  
  
def load(path: str, name: str='Unnamed') -> Language:
    """Loads an `Language` corresponding to a semantic model defined by a JSON file.
    
    Expected Configuration Files:
    
        phonology.csv*      The system of phonemes in the language.
        grammar.csv*        The system of syntactic-semantic update-rule correspondences in the language.
        syntax.csv*         
        lexicon.csv*
        alphabet.csv
        
    * = Required
        
    """
    
    # preprocess - drop '/' from end
    path = path[:-1] if path[-1] == '/' else path
    
    # get struct directory contents
    dir = listdir(f'{path}/struct/')
    ##DEBUG##
    # print(dir)
    
    # check all necessary components present
    assert 'phonology.csv' in dir
    assert 'grammar.csv' in dir
    assert 'syntax.csv' in dir
    assert 'lexicon.csv' in dir
    
    # load datasets
    phonology = pd.read_csv(f'{path}/struct/phonology.csv').reset_index(names='_phonemeDID')
    grammar = pd.read_csv(f'{path}/struct/grammar.csv').reset_index(names='_grammarDID')
    syntax = pd.read_csv(f'{path}/struct/syntax.csv').reset_index(names='_syntaxDID')
    lexicon = pd.read_csv(f'{path}/struct/lexicon.csv').reset_index(names='_lexDID')
    
    # instantiate and return `Language` object
    return Language({
        'phonology':    phonology,
        'grammar':      grammar,
        'syntax':       syntax,
        'lexicon':      lexicon
    }, name=name)
    

def load_information_state(path: str) -> InformationState:
    """Loads an `InformationState` corresponding to a semantic model defined by a JSON file.
    
    Expected Format:
    
        | Key                           | Value                                                                 |
        --------------------------------|-----------------------------------------------------------------------|
        | objective_domain              | Array containing object-names                                         |
        | constant_interpretations      | Key-value pairs corresponding to constant interpretations             |
        | property_interpretations      | Key-value pairs corresponding to property (relation) interpretations  |
        | function_interpretations**    | Key-value pairs corresponding to function interpretations             |
        
        **Note (CJW 12/18/2024): `function_interpretations` currently not working. Throws assertion errors. Need to explore this further, but not crucial to basic performance.
        
    """
    
    # preprocess - drop '/' from end
    path = path[:-1] if path[-1] == '/' else path
    
    # load datasets
    with open(path, "r") as f:
        data = json.load(f)
    
    
    # check all necessary components present
    assert 'objective_domain' in data
    assert 'constant_interpretations' in data
    assert 'property_interpretations' in data
    ## assert 'function_interpretations' in data
    
    # get and preprocess `Model` parameters
    objective_domain = set(data['objective_domain'])
    constant_interpretations = data['constant_interpretations']
    property_interpretations = {R: set([tuple(inherents) for inherents in inherent_subset]) for R, inherent_subset in data['property_interpretations'].items()}
    
    #TODO: Fix this
    ## function_interpretations = {f: [{eval(_input): _output} for _input, _output in graph.items()] for f, graph in data['function_interpretations'].items()}
    
    # instantiate `Model` object
    model = Model(universe=objective_domain, constant_interpretations=constant_interpretations, relation_interpretations=property_interpretations, function_interpretations={}) ## function_interpretations)
    
    
    # instantiate and return `InformationState` object
    return InformationState(model=model) 
 
 
def load_builtin(item: str) -> object:
    """Loads a built-in object from the `idio` package.
    """
    dir = path.dirname(path.abspath(__file__)).replace('\\','/')
    
    
    objects = {
        "eng": {
            "type": "Language",
            "args": {"name": "English"}
        },
        "socrates": {
            "type": "InformationState",
            "args": {}
        }
    }
    
    # try:
    _type = objects[item]['type']
    kwargs = objects[item]['args']
    
    if _type == 'Language':    
        return load(f"{dir}/../language/{item}", **kwargs)
    elif _type == 'InformationState':
        return load_information_state(f"{dir}/../language/eng/models/{item}.json")
    else:
        return None
            
    # except:
        # raise ValueError(f"Item {item} not recognized.")