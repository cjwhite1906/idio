## idio | a minimalist, materialist package for computational and theoretical linguistics.
## (c) Cameron White, 2020-2026
## =======================================================================================

# Import Statements
from IPython.display import display, HTML
from matplotlib import font_manager
from phonetic_manipulation import phonetic_manipulation
from typing import Any, Callable, Dict, List, Iterator, Sequence, Set, Tuple, Type, TypeVar, Union, cast
from collections.abc import Sequence as ABCSequence
from utils.tools import memoized_parameterless_method, contains_subsequence, replace_subsequences, flatten_list, get_list_depth, tuple_to_tree
from anytree import Node, RenderTree
from os import listdir, path
from utils.logic import I, VAR_SEQ, Term, Formula, Model
from nltk.sem.logic import Expression as NLTKExpression
from nltk.sem.logic import *
from utils.logic import Expression

# import utils.logic as logic
import pandas as pd
import re
import json
import secrets
import string
import time
import random



# X-SAMPA / IPA Conversion
def to_IPA(xsampa) -> str:
    """Function to return the IPA symbol for an X-SAMPA code as a string.

    Returns:
        A string representing the IPA symbol for an X-sampa code.
    """
    __phon__ = phonetic_manipulation('X-SAMPA')
    
    # Fixes for known issues with `phonetic-manipulation` package:
    
    ## TODO: Fix // workaround to get only the '_j' superscript. phonetic_manipulation package seems to have an issue with this. The letter z is not used in ksingiak.
    if xsampa == '_j':
        ipa = __phon__.to_IPA('z' + xsampa)[-1] 
    
    ## voiced alveolar approximant (English 'r' sound)
    elif xsampa == 'r\\':
        ipa = u'\u0279'
    
    ## R-colored schwa
    elif xsampa == '@`':
        ipa = u'\u025A'

    else:
        ipa = __phon__.to_IPA(xsampa)

    return(ipa)
    

def handle_n_graphs(text: str, n_graphs: list):
    """Splits up a string, keeping any n-graphs together
    
    Ex:
        ( 'r\\il', ['r\\'] )  ->  ['r\\', 'i', 'l']
    """
    
    symbols = []
    i = 0

    while i < len(text):
        matched = False
        ## check for any n-graph (n > 1) starting at the current position
        for n_graph in n_graphs:
            
            ### DEBUG ###
            ## if debug: print(n_graph, text[i:i+len(n_graph)])
            
            if text[i:i+len(n_graph)] == n_graph:
                symbols.append(n_graph)
                i += len(n_graph)
                matched = True
                break

        if not matched:
            ## add the current character if no n-graph is matched
            symbols.append(text[i])
            i += 1
            
    return symbols
    

# Syntactic Operation Basic Types and Signs
_sign = {'iso': ' ', 'agg': ' + '} ## TODO: , add {'S1': ' > '} to ksingiak extension

# Character value for the null (empty set) symbol    
_NULL_ = u'\u2205'

# Random id string generation
def random_string(length=6):
    alphabet = string.ascii_letters + string.digits
    return ''.join(secrets.choice(alphabet) for _ in range(length))
    
    

class Feature():
    """A categorical feature of a syntactic object, corresponding to its role as a constituent in a syntactic phrase structure. The distinguishing factor in a public object's resultant inclusion in a category (K) following the application of a synthetic rule on a sequence of lower-level public objects. Every category is defined by a set of at least one categorical feature.

    Attributes:
        tag:            Short designator of the feature
        descriptor:     Full description of the usage
    """

    def __init__(self, marker: str, descriptor: str=None):
        """Initializes a `Feature` object.

        Parameters: (same as class attributes)
        """

        # Use provided marker or generate a default like 'PhraseStructure_###'
        self.marker = marker if marker is not None else f"PhraseStructure_{''.join(str(random.randint(0,9)) for _ in range(3))}"
        self.descriptor = descriptor

    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the syntactic feature.

        Returns:
            The standard string representation of the syntactic feature.
        """

        return(f'<{self.marker}>')

    def __eq__(self, other):
        if isinstance(other, Feature):
            return (self.marker == other.marker and self.descriptor == other.descriptor)
        return False

    def __hash__(self):
        return hash(self.marker)

FeatureSet = Set[Feature]


# # # ===== PUBLIC OBJECTS ===== # # #

class PublicObject:
    """An idealized object which is understood to play a role in some synthetic schema. This includes all signs and syntactic objects.

    Attributes:
        marker (`str`):         Unique symbolic identifier for the object.
        language (`Language`):  The language-conditions under which the object is intuited.

    """

    def __init__(self, marker: str):
        """Initializes a `PublicObject`.

        Parameters:
            marker: Symbolic marker for the object.
        """
        self.marker = marker


    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the lexeme.

        Returns:
            The standard string representation of the lexeme.
        """

        return(f'PublicObject | {self.marker}')


class Sign(PublicObject):
    """A stimulus, some material cause of sensory input which elicits a meaningful update to the mental information-state of an individual. A sign could be, for example, some symbolic expression intended to represent a mathematical or logical construct (x, y, =, etc.). More generally, a sign is understood to be a physical object or event which is recognizeable as possessing some basic, socially-regularized characteristic, i.e. its shape, color, sound, etc. such that it is (ideally) easily identifiable and distinguishable from others, invoking some mental process associated with its significance. The sign may be thought of as the external correlate to which an individual may respond with an update on the  information-state held by the mind.

    Attributes:
        _id (`str`):            Unique identifier for the syntactic object.
        qualisign (`str`):     The manner of presentation in which the sign is displayed.

    Methods:
        (None)

    """

    def __init__(self, id: str=None, qual: str='VERBAL'):
        """Initializes a `Sign` object.

        Attributes:
            _id:            The unique identifier for the `Sign` object
            qualisign:     The quality or mode of presentation that a sign embodies
                {'VERBAL', 'WRITTEN'}, default 'WRITTEN'

        """
        _id = '#' + random_string() if not id else id
        super().__init__(marker=_id)
        self._id = _id

        self.qualisign = qual
        if qual != 'VERBAL':
            if qual in {'WRITTEN'}:
                self.qualisign = qual
            else:
                raise ValueError('Invalid type specification')
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the sign.

        Returns:
            The standard string representation of the sign.
        """
        
        return(f'Sign | ({self.qualisign}) {self._id}')
        

class SpeechAct(Sign):
    """A single instance or occurrence of some verbal sign, meaningful only if it possesses a corresponding update-function on the "shared" information-state of some discourse setting.

    Attributes:
        _id (`str`):            Unique identifier for the utterance (inherited from Sign).

    Methods:
        (None)

    """

    def __init__(self, id: str=None):
        """Initializes a `SpeechAct` object as a verbal Sign.
        """
        super().__init__(id=id, qual='VERBAL')

    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the utterance.

        Returns:
            The standard string representation of the utterance.
        """

        return(f'SpeechAct | #{self._id}')
 

# # # ===== ORTHOGRAPHY ===== # # #

   
class Letter(Sign):
    """A symbol representing one or more specific sounds (phonemes) in a language.

    Attributes:
        _id (`int`):                            Unique integer identifier for the letter.
        token (`str`):                          Unique lookup string to easily access a letter from the standard QWERTY keyboard.
        phonemes (`Tuple[Phoneme, ...]`):        The `Phoneme` objects this letter may represent, in order of frequency.
        upper (`str`):                          The uppercase character-form of a letter.
        lower (`str`):                          The lowercase character-form of a letter.

    Methods:
        is_digraph():                           Checks if the letter is a digraph.
        is_trigraph():                          Checks if the letter is a trigraph.
        is_nonstandard():                       Checks if the letter is a non-standard character.


    """

    def __init__(self, _id=None, token: str=None, phonemes=None, upper: str=None, lower: str=None):
        """Initializes a `Letter` object.

        Parameters:
            _id:        Unique integer identifier for the letter.
            token:      Lookup string for the letter (e.g. ``'a'``).
            phonemes:   X-SAMPA string, comma-separated X-SAMPA string, or sequence of X-SAMPA
                        strings / ``Phoneme`` objects representing the sounds this letter may make.
                        The first entry is treated as the primary (default) pronunciation.
            upper:      Comma-separated hex Unicode codepoints for the uppercase form. Defaults to
                        ``token.upper()``.
            lower:      Comma-separated hex Unicode codepoints for the lowercase form. Defaults to
                        ``token.lower()``.
        """
        super().__init__()

        self._id = _id
        self.token = token

        if phonemes is None:
            self.phonemes: Tuple[Phoneme, ...] = ()
        elif isinstance(phonemes, str):
            self.phonemes = tuple(Phoneme(x.strip()) for x in phonemes.split(','))
        else:
            self.phonemes = tuple(p if isinstance(p, Phoneme) else Phoneme(p) for p in phonemes)
        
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
        
        return(f'Letter | {self.upper} {self.lower}')
        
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

SymbolicInventory = Dict[str, Sign]        


# TODO: Abugida, Abjad, etc.
class Alphabet:
    """The working inventory of sounds pronounceable by speakers of a language.

    Attributes:
        data (`pd.DataFrame`):      The phonological inventory datastructure
        letters (`dict[Letter]`):   The set containing all `Letter` objects used in the language

    Methods:
        get():                      Look up a letter of the alphabet based on its reference string.
        show():                     Display the tabular representation of the phonemic inventory.

    """
    
    def __init__(self, data: pd.DataFrame):
        """Initializes an `Alphabet` from an orthographic dataset.

        Parameters:
            data: the dataset of all phonemes used in the language.
        """
        self._data = data
        
        # Create the inventory of `Phoneme` objects, each being accessible by its X-SAMPA code
        self.letters: SymbolicInventory = {}
        for key, row in self._data.iterrows():
            _ref, _sound, _upper, _lower = row.values
            l = Letter(token=_ref, phonemes=_sound, upper=_upper, lower=_lower)
            self.letters[_ref] = l
            self._data.loc[key, 'LetterObject'] = l

        # Reorder data structure columns
        cols = ['Marker', 'SoundXSAMPA', 'UpperCaseUnicode', 'LowerCaseUnicode', 'LetterObject']
        self._data = self._data[cols]
            
    def get(self, ref) -> Letter:
        """Gets the letter designated by a given reference string.

        Returns:
            The `Letter` object associated with a given reference (lookup) string.
        """
        return(self.letters[ref])
        
    def show(self):
        """Display the alphabet as a grid of letter cards, each showing the uppercase
        form, lowercase form, and IPA rendering of every associated sound.

        Display style inspired by the alphabet charts at omniglot.com (Simon Ager).
        """
        from IPython.display import display, HTML

        card_style = (
            'display:inline-flex;flex-direction:column;align-items:center;'
            'padding:5px 8px;margin:2px;min-width:44px;background:transparent;vertical-align:top;'
        )
        cells = []
        for letter in self.letters.values():
            sounds = '[' + '/'.join(p.ipa for p in letter.phonemes) + ']' if letter.phonemes else '—'
            cells.append(
                f'<div style="{card_style}">'
                f'<span style="font-size:20px;font-weight:600;line-height:1.3">'
                f'{letter.upper}&nbsp;{letter.lower}</span>'
                f'<span style="font-size:13px;margin-top:3px;font-family:serif;'
                f'line-height:1.5;text-align:center">{sounds}</span>'
                f'</div>'
            )

        row = lambda sl: (
            '<div style="display:flex;flex-wrap:nowrap;gap:2px;margin-bottom:4px">'
            + ''.join(sl) + '</div>'
        )
        html = (
            '<div style="font-family:sans-serif">'
            + row(cells[:10]) + row(cells[10:20]) + row(cells[20:])
            + '</div>'
        )
        display(HTML(html))
    
    



# # # ===== PHONOLOGY ===== # # #

class Phoneme(SpeechAct):
    """A single contrastive sound unit.

    Attributes:
    
        **See `SpeechAct`.
        
        xsampa (`str`):     Extended Speech Assessment Methods Phonetic Alphabet (X-SAMPA) representation of the phoneme.
        ipa (`str):         International Phonetic Alphabet (IPA) representation of the phoneme.
    
    Methods:
        is_consonant():     Checks if the phoneme is a consonant.
        is_vowel():         Checks if the phoneme is a vowel.

    """
    
    def __init__(self, xsampa: str):
        """Initializes a `Phoneme` object.

        Parameters:
            xsampa: XSAMPA representation of the phoneme.
        """
        super().__init__(id=xsampa)
        self.xsampa = xsampa

        ## drop brackets (if needed)
        if re.search(r'^\[.*\]$', xsampa):
            xsampa = xsampa[1:-1]

        self.ipa = to_IPA(xsampa)
        
        
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the phoneme.

        Returns:
            The standard string representation of the phoneme.
        """
        return(f'/{self.ipa}/')

    def __eq__(self, other) -> bool:
        if isinstance(other, Phoneme):
            return self.xsampa == other.xsampa
        return False

    def __hash__(self) -> int:
        return hash(self.xsampa)

    def is_consonant(self) -> bool:
        """Checks if the phoneme is a consonant.

        Returns:
            ``True`` if the given string is a consonant, ``False`` otherwise.
        """   
        __phon__ = phonetic_manipulation('X-SAMPA')
        return(self.ipa in __phon__.consonants)
        
    def is_vowel(self) -> bool:
        """Checks if the phoneme is a vowel.

        Returns:
            ``True`` if the given string is a vowel, ``False`` otherwise.
        """   
        __phon__ = phonetic_manipulation('X-SAMPA')
        return(self.ipa in __phon__.vowels)
        
PhonemicSequence = List[Phoneme]          
    


class SyntacticObject(PublicObject):
    """A non-primitive Synthetic Object. One which is itself the product of the application of at least 1 synthetic construction operation and is understood to possess some corresponding meaning in a language.

    Defined by a triple of a sign S, a set K of categorical features, and a set F0 of syntactic rules governing its utilization, i.e.

        < S, K, F0 >

    S = The sign which represents it
    K = The set of features
    F = The set of syntactic rules governing its construction

    Attributes:
        sign (`Sign`):              The sign associated with this syntactic object.
        features (`FeatureSet`):    Non-empty set of categorical features defining the object's syntactic category.
        rules (`Set[SyntheticRule]`): Set of synthetic rules that have been applied to produce this object.


    """

    def __init__(self, marker: str, features: FeatureSet, sign: Sign = None):
        super().__init__(marker)
        if not features or not all(isinstance(f, Feature) for f in features):
            raise ValueError("features must be a non-empty set of Feature instances.")
        self.features = features
        self.sign = sign
        self.rules: Set[SyntheticRule] = set()

    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the lexeme.

        Returns:
            The standard string representation of the lexeme.
        """

        return(f'SyntacticObject | {self.marker}')

SyntacticChain = List[SyntacticObject] 




# # # ===== MORPHOLOGY / LEXICON ===== # # #

## TODO: Make phonemes a class method. Per Chomsky (1957), morphemes are thought of as an intermediate "level" between sentences and phonemes. Words should have morphemes, morphemes phonemes.
## TODO: Has a Semantic-Conceptual Framework category (ksingiak.py)
## TODO: Has a usage description in a meta-language (EN)
## TODO: Has an orthographical representation in the ksingiak alphabet
## TODO: Has a set of HuggingFace or other similar NLP model tokens involving similar English words
## TODO: Has a concept-spatial vector representation
class Lexeme(SyntacticObject):
    """A conveyor of intensional-semantic meaning, affording the speakers of a language a certain use-value in context. 
    
    **Note: `Lexeme` objects do not have their own unique identifier, as two separate syntactic objects consisting of the same morpheme or sequence of morphemes are understood to constitute the same lexeme. The token string and gloss string are thus understood to be the unique identifiers for a lexeme.
    
    Attributes:
    
        **See `SyntacticObject`.
        
        phonemes (`PhonemicSequence`):          Sequence of phonemes constituting the lexeme.
        grammar (`GrammarRule):          Grammar rule corresponding to the lexeme.
        
    
    
    """
    
    def __init__(self, marker: str, features: FeatureSet, token: str = None, sign: Sign = None):
        """Initializes a `Lexeme` object from a morphological gloss string or SyntacticChain.
        """
        if token is not None and not token.isascii():
            raise ValueError(f"token must contain only ASCII characters, got {token!r}")
        super().__init__(marker, features, sign)
        self.token = token

    @memoized_parameterless_method
    def __repr__(self) -> str:
        return f'Lexeme | /{self.marker}/'

    def is_word(self) -> bool:
        return isinstance(self, Word)

    def transcribe(self, fmt='IPA') -> str:
        """The standard phonetic transcription of the lexeme.

        Returns:
            The standard transcription string from the sequence of `Phoneme` objects associated with the standard pronunciation of a lexeme.

        """
        if fmt == 'XSAMPA':
            return ''.join([p.xsampa for p in self.phonemes])
        elif fmt == 'IPA':
            return ''.join([p.ipa for p in self.phonemes])
        else:
            raise ValueError(f"Unsupported transcription system specified: {fmt}")
            
LexemicSequence = Tuple[Lexeme] 


class Morpheme(Lexeme):
    """A single coherent and INDIVISIBLE unit of intensional-semantic meaning.

    Attributes: 
    
        **See `Lexeme`.
        
        gloss_text (`str`):         The example line of the Leipzig gloss of a morpheme.
        gloss_morphemic (`str`):    The morphological line of the Leipzig gloss of a morpheme.

    """
    
    def __init__(self, marker: str, features: FeatureSet, token: str = None, sign: Sign = None):
        """Initializes a `Morpheme` object from a gloss string or SyntacticChain.
        """
        super().__init__(marker, features, token, sign)

    @memoized_parameterless_method
    def __repr__(self) -> str:
        return f'/{self.marker}/'


MorphemicSequence = Tuple[Morpheme]  

## TODO: Has a pronunciation consisting of a Phoneme sequence derived from the Phonemes of the individual Morpheme objects
## TODO: Make it a default that the phonemic sequence is the concatenation of the phoneme sequences of the morphemes of a Word. But may be different as specified explicitly
## TODO: Has an approximate translation in a meta-language (EN)
## TODO: Method to print as string, options to show gloss, pronunciation, and-or translation
## TODO: Has logical content expressible in nth-order predicate logic. Method to translate this to MQSA.
## TODO: Has a concept-spatial vector representation derived from its constituent Morpheme objects.
class Word(Lexeme):
    """A single coherent (but not necessarily indivisible) unit of intensional-semantic meaning.
    
    Attributes: 
    
        **See `Lexeme`.
        
        gloss_text (`str`):                 The example line of the Leipzig gloss of a word.
        gloss_morphemic (`str`):            The morphological line of the Leipzig gloss of a word.
        morphemes (`MorphemicSequence`):    The sequence of morphemes constituting the word.
        phonemes (`PhonemicSequence`):      The sequence of phonemes constituting the word.
    
    """
    
    def __init__(self, marker: str, lexemes: LexemicSequence, features: FeatureSet, token: str = None, sign: Sign = None):
        """Initializes a `Word` object from a gloss string or SyntacticChain.
        """

        assert is_lexemic_sequence(lexemes)

        super().__init__(marker, features, token, sign)
        self.morphemes = lexemes

    @memoized_parameterless_method
    def __repr__(self) -> str:
        return f'/{self.marker}/'


class PhraseStructure(SyntacticObject):
    """An idealized structure containing the hierarchically ordered syntactic elements of a sentence.

    ---
    See Chomsky, 1957 p. 26--33.

    Attributes:
    
        **See `SyntacticObject`.
        
        chain (`SyntacticChain`):           Ordered sequence of syntactic objects making up the Phrase Structure
        constituents (`SyntacticChain`):    The ordered pair of directly constituent syntactic objects comprising the branches of the structure.
        struct (`dict`)                     Hierarchically-ordered structure of syntactic objects
    """
    
    def __init__(self, marker: str, left: SyntacticObject, right: SyntacticObject, features: FeatureSet):
        
        """
        Parameters:
            marker: Label for the resulting phrase structure.
            left:   Left constituent syntactic object.
            right:  Right constituent syntactic object.
            features: Feature set for the head of this structure.
        """

        assert is_lexemic_sequence([left, right])

        if not features or not all(isinstance(f, Feature) for f in features):
            raise ValueError("features must be a non-empty set of Feature instances.")

        self.token = marker
        self.sign = None
        self.features = features

        self.constituents = (left, right)
        
        # TODO: make iso, agg, agg1, agg2, etc. into functions taking strings as args and resulting in the proper full words. Think about how to handle phonotactic rules i.e. /k/ + /z/ -> /ks/
        # # sign
        # if syntactic_operation == 'iso':
        #     self.sign = left.sign + ' ' + right.sign
        # elif syntactic_operation == 'agg':
        #     self.sign = left.sign + right.sign
        # else:
        #     raise ValueError(f"Invalid syntactic operation type specified: {syntactic_operation}")

        # phonemes
        self.phonemes = left.phonemes + right.phonemes

        # linear sequence of syntactic objects (syntactic chain)
        if isinstance(left, Lexeme) and isinstance(right, Lexeme):
            self.chain: SyntacticChain = (left, right)
        else:
            self.chain: SyntacticChain = tuple(flatten_list([list(s.chain) if isinstance(s, PhraseStructure) else s for s in (left, right)]))


        ## Still needed?
        # # compose the constituents to create the head of the branch-structure
        # S = self.compose(left, right, features=features, operation=syntactic_operation)

        # # quick-reference struct for analytic levels
        self.strata = {
            'signs':    (self.token, left.sign, right.sign),
            'features': (self.features, left.features, right.features)
        }
        
        
        
    
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the Phrase Structure.

        Returns:
            The standard string representation of the Phrase Structure.
        """
        
        return(f'PhraseStructure | {self.token}')
        
        
    # def compose(self, s1: SyntacticObject, s2: SyntacticObject, features: str, operation: str):
        # """
        # `operation` types
            # 'iso':  Isolative Addition
            # 'agg':  Agglutination
            
        # Returns:
            # `Word` + `Morpheme`     ->      `Word`*
            # `Morpheme` + `Morpheme` ->      `Word`*
            # `Word` `Word`           ->      `SyntacticChain`
            
        # *Note: assumes that the result is a `Word`, with no judgement made as to the validity. Ths should be checked separately, i.e. by checking if its spelling appears as an entry in `Language.struct['lexicon']`.
            
        # """
        
        # # `Word` + `Morpheme` -> `Word`
        # # `Morpheme` + `Morpheme` -> `Word`
        # if operation == 'agg':
            
            # # **Note: `semantics` parameter will default to `None`, since we need to construct a meaning anchored in use-value in context separately using semantic rules.
            
            # if isinstance(s1, Lexeme) and isinstance(s2, Lexeme):
                # lexemes = (s1, s2)
            # elif isinstance(s1, PhraseStructure) and isinstance(s2, Lexeme):
                # lexemes = s1.chain + (s2,)
            # elif isinstance(s1, Lexeme) and isinstance(s2, PhraseStructure):
                # lexemes = (s1,) + s2.chain
            # else:
                # raise TypeError(f"Invalid input types for agglutinative addition: {type(s1)}, {type(s2)}")
            
            
            # result = Word(
                # token = s1.token + s2.token, 
                # phonemes = s1.phonemes + s2.phonemes, 
                # lexemes = lexemes, 
                # features = features
            # )
            
        # # `Word` `Word` -> (`Word`, `Word`)
        # elif operation == 'iso':
            # return (s1, s2)
            
        # else:    
            # pass
        
        # # Check on Semantic-Conceptual Framework Rule #0
        # # [`OntologicalPrimitive`, `DialecticPrimitive` * n , `FunctionalTag`] -> `Word`
        # if isinstance(result, list) and \
        # (result[0].morphological_class_id == 1 \
        # and {m.morphological_class_id for m in result[1:-1]} == {2} \
        # and result[-1].morphological_class_id == 3):
            # # print(result, features)
            # return Word(result, features=features)
        
        
    def show_tree(self, level='features'):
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
           

 
# TODO: Has a truth-valuation in a Dynamic Semantic Model
# TODO: Has a logical formula
# TODO: is_grammatical() = do the constituent syntactic objects form a PhraseStructure with "S" (or other designator as specified) as its head Feature?
class Sentence(PhraseStructure):
    """A PhraseStructure conveying a complete thought in a given language.

    Attributes:
        syntactic_chain (`SyntacticChain`):     Linear sequence of syntactic objects.
        phrase_structure (`PhraseStructure`):   Full tree-structure of syntactic relations (optional).
    """

    def __init__(self, input: object=None, interpret_structure: bool=False):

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
        """Gives string representation of the sentence.

        Returns:
            The standard string representation of the sentence.
        """
        return(f"Sentence | '{' '.join([s.token for s in self.syntactic_chain])}'")


class SentenceFragment(PhraseStructure):
    """A PhraseStructure representing an incomplete or partial syntactic structure —
    one that does not form a full, grammatically self-contained sentence.

    Attributes:
        syntactic_chain (`SyntacticChain`):     Linear sequence of syntactic objects.
        phrase_structure (`PhraseStructure`):   Partial tree-structure of syntactic relations (optional).
    """

    def __init__(self, input: object=None, interpret_structure: bool=False):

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
        """Gives string representation of the sentence fragment.

        Returns:
            The standard string representation of the sentence fragment.
        """
        return(f"SentenceFragment | '{' '.join([s.token for s in self.syntactic_chain])}'")
       
 
 

 
# # # ===== UPDATE SEMANTICS ===== # # #

## TODO: Identity function
class SemanticMergeError(Exception):
    """Special class of error for semantic operations
    """
    pass
    
class SyntacticMergeError(Exception):
    """Special class of error for syntactic operations
    """
    pass
    

_SEMANTIC_RULE_VAR_INDEX = 0

class SemanticRule:
    """A lambda-function describing the application of one expression on another.

    `G0` and `G1` are the pre-defined *structural semantic rules*, which encode the two
    canonical argument orders (`z(x)(y)` and `z(y)(x)`) used during syntactic merge.
    Custom `SemanticRule` objects may be defined freely for any other semantic operation.

    Attributes:
        marker (`str`):     Unique identifier for the rule.
        expression (`str`): Encodes the logic-functional application order.

    Methods:
        apply():            Applies the rule to specified inputs.
    """

    def __init__(self, marker: str, expression: str):
        """Initializes a `SemanticRule` object from specified input parameters.

        Parameters:
            marker:     Unique identifier string. `'G0'` and `'G1'` are reserved for the
                        structural semantic rules; any other marker defines a custom rule.
            expression: NLTK logic string encoding the application order.
        """
        self.marker = marker

        # replace x0/y0/z0 with xN/yN/zN, where N increments each time a SemanticRule 
        # is created. This uses a module-level counter to keep a running in-memory count
        global _SEMANTIC_RULE_VAR_INDEX
        _SEMANTIC_RULE_VAR_INDEX += 1
        expression = re.sub(r'([xyz])0', lambda m: f"{m.group(1)}{_SEMANTIC_RULE_VAR_INDEX}", expression)
        self.expression = NLTKExpression.fromstring(expression)
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the semantic rule.

        Returns:
            The standard string representation of the semantic rule.
        """
        
        return(f"SemanticRule | {self.expression}")

    def apply(self, z: Union[Callable, NLTKExpression], x: Union[Expression, NLTKExpression], y: Union[Expression, NLTKExpression]):
        """Applies the operative `z` to arguments `x` and `y` according to this rule's order.

            G0.apply(z, x, y)   →   z(x)(y)
            G1.apply(z, x, y)   →   z(y)(x)

        `z` is the head function of the construct. For structural rules (`G0`, `G1`), `z`
        may be a Python-native callable or an `NLTKExpression`. For custom rules, `z` must
        be an `NLTKExpression`; the stored lambda then determines the application order via
        `ApplicationExpression` triple-application and simplification.

        Parameters:
            z: The operative — a Python callable (structural rules only) or `NLTKExpression`.
            x: The first argument — an `Expression` or `NLTKExpression`.
            y: The second argument — an `Expression` or `NLTKExpression`.

        Returns:
            The result of applying `z` to its arguments in the order encoded by this rule.
        """
        if isinstance(z, NLTKExpression):
            return ApplicationExpression(
                ApplicationExpression(
                    ApplicationExpression(self.expression, z), x), y).simplify()
        elif callable(z):
            if self.marker == 'G0':
                return z(x)(y)
            elif self.marker == 'G1':
                return z(y)(x)
            else:
                raise SemanticMergeError(
                    f"Python callable operatives are only supported for the structural rules G0 and G1; "
                    f"pass z as an NLTKExpression for custom rules"
                )
        else:
            raise SemanticMergeError(f"z must be a callable or NLTKExpression, got {type(z).__name__}")


# Structural semantic rules: the two canonical argument orders for syntactic merge.
G0 = SemanticRule(marker='G0', expression='\Z x y . Z(x)(y)')
G1 = SemanticRule(marker='G1', expression='\Z x y . Z(y)(x)')


class SyntheticRule:
    """A rule (F) of the form

        α → β

    constituting a mapping from a set of public objects to a set of objects belonging to some category, where α represents a sequence of public objects of length n ≥ 1, and β a single, "larger" public object. Whenever α occurs as a sequence of public objects marked by signs recognized in a language, that occurrence may be replaced by β, indicating a new object marked by a sign which is itself the result of some or another morpho-synthetic operation (and the particular forms which these may assume are manifold, i.e. phonemic construction, agglutinaton, isolative addition, transmigration, etc.)

    Attributes:
        category (`FeatureSet`):    The set of categorical features of the public object produced by the rule.
    """

    def __init__(self, category: FeatureSet):
        self.category = category


## TODO: merge() = S1 S2 --> S3 (Understands juxtapose() versus agglutinate() depending on 'A B -> C' versus 'A + B -> C'. Also reads and understands specific morphological/lexical class based on content in square brackets, i.e. 'A[P]' means 'A such that A is a pronoun'
class SyntaxRule(SyntheticRule):
    """A rule governing the production of a SyntacticObject from two constituent SyntacticObjects. Syntax encapsulates the set of syntactic rules which operate on idealized syntactic objects and recursively generate a Phrase Structure corresponding to a grammatically correct sentence. The (more-or-less) objective component of language which is conditioned by common convention and mutual intelligibility.

    If x and y are two syntactic objects, as may constitute the constituents of a basic branched syntactic phrase structure, we may define a rule F_STX such that:
    
        λx λy . MERGE(x,y)
    
    where MERGE indicates the linguistic merge-operation. See Chomsky (1995).

    A pair of syntactic objects x, y meets the rule criteria for a syntactic rule F_STX if and only if ALL of the required features are contained in the features of the constituents, i.e.
    
        F_STX(x, y) is defined ⟺ K₁(x) ∧ K₂(y)
    
    where K₁(x) is taken to mean that x is in the category of objects with features exactly equal to K₁, and likewise for y and K₂(y), respectively.

    Attributes:
        constituents (list[`tuple`]):       The syntactic feature(s) of the constituents in the application of the syntactic rule.
        head (`tuple`):                     The syntactic feature(s) of the head in the application of the syntactic rule.
        formula (`str`):                    The string formula for the rule.
        marker (`str`):                     Short code for the rule.
        operation (`str`):                  The form taken on by the merge operation in the application of the syntactic rule.
        
    Methods:
        merge():                        Applies the syntactic rule upon its constituents.
    """

    def __init__(self, marker: str, formula: str, constituents: tuple, head: Feature, operation: str):
        """Initializes a `SyntaxRule` object from specified input parameters.

        Parameters:
            marker:     Short-form symbolic marker specifying the shorthand name of the rule
            formula:    Specifies the syntactic operation and constituents
                '+' (plus):     specifies an agglutination operation
                ' ' (space):    specifies an isolative addition operation
        """
        super().__init__({head})
        self.marker = marker
        self.operation = operation
        self.constituents = constituents
        self.head = head
        
        # render X-SAMPA as IPA in formula for lexeme-rules
        if re.search(r'^\[.*\]', formula):
            phonetic = re.search(r'^\[.*\]', formula).group()[1:-1]
            phonetic_symbols = handle_n_graphs(phonetic, n_graphs=[x for x in phonetic_manipulation('X-SAMPA').ipa_x if len(x) > 1])
            ipa_symbols = [to_IPA(s) for s in phonetic_symbols]
            ipa = '/'+''.join([to_IPA(p) for p in ipa_symbols])+'/'
            formula = formula.replace('['+phonetic+']', ipa)
        formula = formula.replace('->', u'\u2192')
            
        self.formula = formula
        
       
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the syntactic rule.

        Returns:
            The standard string representation of the syntactic rule.
        """
        return(f"SyntaxRule | {self.formula}")
        
        

    def apply(self, *args: Union[SyntacticObject, SyntacticChain], marker: str = None, strict: bool = False) -> SyntacticObject:
        """Performs the syntactic component of the linguistic merge-operation.

        May be called with a SyntacticChain or individual positional arguments:

            rule.apply([s1, s2])
            rule.apply((s1, s2))
            rule.apply(s1, s2)
            rule.apply(s1)      # s2 defaults to None

        Parameters:
            *args:  A single `SyntacticChain` (list, tuple, etc.), or one or two `SyntacticObject` instances.
            marker: Optional label for the resulting `PhraseStructure`.
            strict: If ``True``, raises a `SyntacticMergeError` when constituents do not match the rule criteria.
                    If ``False``, returns the unaltered input sequence instead.

        Returns:
            A PhraseStructure, or the unaltered input sequence if strict=False and features do not match.
        """
        # normalise into a SyntacticChain of length 1 or 2
        if len(args) == 1 and isinstance(args[0], ABCSequence):
            seq: SyntacticChain = list(args[0])
        else:
            seq: SyntacticChain = list(args)

        if len(seq) == 1:
            s1, s2 = seq[0], None
        elif len(seq) == 2:
            s1, s2 = seq
        else:
            raise SyntacticMergeError("Must specify a sequence of length 1 or 2")

        xi_1 = {self.constituents[0]}
        xi_2 = {self.constituents[1]}

        ## check that the pair of syntactic objects meets the rule criteria
        ## i.e. if ALL of the required features (defined by K1, K2) are contained in the features of alpha and beta, respectively
        s1_match = len(set(s1.features).intersection(set(xi_1))) == len(xi_1)
        s2_match = s2 is not None and len(set(s2.features).intersection(set(xi_2))) == len(xi_1)

        if s1_match and s2_match:
            ## TODO: account for syntactic rules with multi-feature constituents (?)
            return PhraseStructure(marker if marker is not None else f"PS_#{random_string()}", s1, s2, {self.head})

        else:
            if strict:  # if `strict` is set to `True`, raise an error
                raise SyntacticMergeError("Constituents do not match the syntactic features necessary to apply this rule!")
            else:       # if `strict` is set to `False`, simply return the unaltered input `SyntacticChain`
                return seq
                
    def integrate(self, seq: SyntacticChain, first_instance_only: bool=False) -> SyntacticChain:
        """Modifies a `SyntacticChain` by carrying out a lowest-level act syntactic merge operation(s), replacing every two consecutive syntactic objects containing the syntactic features of the constituents associated with a given syntactic rule with a new syntactic object having the syntactic feature corresponding to the head as specified by the rule.
        
        Parameters:
            seq (`SyntacticChain`):         A syntactic chain, i.e. some sequence containing syntactic objects; either 
                                            `Word`, `Morpheme`, or `PhraseStructure`.
            first_instance_only (`bool`):   Do we want the integration step to stop after the first pair of applicable syntactic 
                                            objects is found? Default is `False`.
        
        Returns:
            tuple: A modified tuple with the specified sets replaced.
        """
        ## rule gives left, right, head
        left = self.constituents[0] 
        right = self.constituents[1]
        head = self.head
        operation = self.operation
        
        ## convert to a list to allow modifications
        input_list = list(seq)
        
        ## iterate through the list to find consecutive sets with element_a and element_b
        for i in range(len(input_list) - 1):
            if i < len(input_list) - 1:
                s1 = input_list[i]
                s2 = input_list[i + 1]
                #debug
                print(s1.features, s2.features)
                if left in s1.features and right in s2.features:
                    
                    ## replace the two syntactic objects with a new phrase structure having the rule consequent head feature
                    input_list[i:i + 2] = [PhraseStructure(f"PS_#{random_string()}", s1, s2, {head})]
                    
                    if first_instance_only:
                        break  ## stop after the first replacement
        
        ## convert back to tuple and return
        return tuple(input_list)


class ConstructionRule(SyntheticRule):
    """A rule governing the synthetic construction of a Lexeme from a fixed sequence of Phonemes.

    Attributes:
        category (`FeatureSet`):        The set of categorical features of the object produced by the rule.
        phonemes (`PhonemicSequence`):  The required phoneme sequence for this construction.
        is_word (`bool`):               If ``True``, the product of ``apply()`` is a ``Word``; otherwise a ``Morpheme``.
        token (`str`):                  Optional ASCII token override. Defaults to the XSAMPA concatenation of ``phonemes``.
    """

    def __init__(self, phonemes: Sequence[Phoneme], category: FeatureSet, is_word: bool = False, token: str = None):
        if token is not None and not token.isascii():
            raise ValueError(f"token must contain only ASCII characters, got {token!r}")
        super().__init__(category)
        self.phonemes = tuple(phonemes)
        self.is_word = is_word
        self.token = token

    @memoized_parameterless_method
    def __repr__(self) -> str:
        ipa = ''.join(p.ipa for p in self.phonemes)
        features = '{' + ','.join(repr(f) for f in self.category) + '}'
        return f'ConstructionRule | /{ipa}/ → {features}'

    def apply(self, *args: Union[Phoneme, Sequence[Phoneme]]) -> Union['Word', 'Morpheme', Tuple[Phoneme, ...]]:
        """Applies the construction rule if the supplied phonemes exactly match the rule's required sequence.

        The supplied phonemes are compared against ``self.phonemes``. If they match exactly, a
        ``Morpheme`` or ``Word`` is returned depending on ``self.is_word``. If they do not match,
        the input is returned unchanged — analogous to the behaviour of ``SyntaxRule.apply()``
        on a feature mismatch.

            F.apply(p1, p2, p3)   →   Morpheme(token)          (match, is_word=False)
            F.apply(p1, p2, p3)   →   Word([morpheme], ...)     (match, is_word=True)
            F.apply(p1, p2, p3)   →   (p1, p2, p3)             (no match)

        Parameters:
            *args:  A single ``Sequence[Phoneme]`` (list, tuple, etc.), or any number of ``Phoneme`` objects.

        Returns:
            A ``Morpheme`` (``is_word=False``) or ``Word`` (``is_word=True``) on a successful match,
            or the input phoneme tuple unchanged on a mismatch.
        """
        phonemes: Tuple[Phoneme, ...] = tuple(args[0]) if len(args) == 1 and isinstance(args[0], ABCSequence) else tuple(args)
        if phonemes != self.phonemes:
            return phonemes
        ipa = ''.join(p.ipa for p in phonemes)
        token = self.token if self.token else ''.join(p.xsampa for p in phonemes)
        morpheme = Morpheme(ipa, self.category, token=token)
        morpheme.phonemes = self.phonemes
        morpheme.sign = self.phonemes
        if self.is_word:
            word = Word(ipa, [morpheme], self.category, token=token)
            word.phonemes = self.phonemes
            word.sign = self.phonemes
            word.rules.add(self)
            return word
        morpheme.rules.add(self)
        return morpheme


class GrammarRule:
    apply = lambda self, x: I(x)

    def __init__(self, marker: str, F: SyntheticRule, G: SemanticRule):
        self.marker = marker
        self.syntactic_rule = F
        self.semantic_rule = G
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the semantic rule.

        Returns:
            The standard string representation of the semantic rule.
        """
        return(f'GrammarRule | {self.syntactic_rule.__repr__()} : {self.semantic_rule.__repr__()}')
    
    def merge(self, seq: SyntacticChain): 
        """Carries out both aspects of the linguistic merge-operation. The merge operation as 
        described by Chomsky is a binary operation that takes two syntactic objects (which can be 
        words or already-built structures) and combines them into a new, hierarchically structured 
        unit. The output is a set containing the two merged elements.

            Input: Two syntactic objects (α and β).
            Output: A new object K = {α, β}.
            Label: One of the elements (α or β) typically projects its label to K, determining 
            the syntactic category of the new unit (e.g., a Verb Phrase (VP) or a Noun Phrase (NP)).

        `idio` conceives of the merge operation as necessarily the associate of a grammar-rule, where
        the product is a phrase structure (containing the two merged elements) posessing a head with 
        a single syntactic feature.

        There are two aspects of the operation, one public (F) and one private (G), each coinciding 
        with one another.

            F : G
        
        Returns:
            A syntactic phrase structure and logical expression.

        References:
            Chomsky (1995) "The Minimalist Program"
            Chomsky (2000) "Minimalist Inquiries: The Framework"
        """
        return self.syntactic_rule.apply(seq), self.semantic_rule.apply(seq)
        
        
        
## TODO: analyze() - takes 
##   i) a MorphemicSequence of `Morpheme` objects --> `Word`, or
##   ii) a list of `Word` objects --> `Sentence`
## TODO  is_valid(SpeechAct) i.e. obeys phonotactics
## TODO: is_word(SpeechAct)

## RuleSet = List[Tuple[GrammarRule, GrammarRule]]
     
class Language:
    """Models the apparatus by which a language is materialized, wherein a set of conventions are adopted concerning the function of a finite set of syntactic rules and semantic rules, together associating the operations involving some particular set of signs with the logical characterization of updates on information-states within a dynamic update-semantic system.

    Attributes:
        struct (`dict`): The philosophically basic constructs that define a language. Contains the following entries:
            sylect:         The set of the syntactic rules and primitives constituting the material character of the language.
            idiolect:       The set of the semantic rules and primitives constituting the mental character of the language.
            grammar:        The pairing of syntactic rules and semantic rules constituting the use of the language.
            
        The following attributes are the technically/analytically superstructural breakdowns that may be used to study and characterize a given language:
            lexicon:        The lexical inventory setting up the words and morphemes used in the language.
                ** Here, we set up the usage of the word "token" as the marker of a lexeme for computational purposes.
            phonology:      The system of all sounds used in the language.
            syntax:         The system of syntactic rules of the language.
            
        _fmt_string (`str`): Formatting string used for HTML output.
        
    Methods:
        decode_gloss():         Produce a `MorphemicSequence`, `SyntacticChain`, `Word`, or `Sentence` from a gloss string.
        display():              Show some linguistic analytic data as a table.
        get_leipzig_items():    Returns the lines of the Leipzig gloss of a `Morpheme` with proper hyphenation.
        get_leipzig():          Returns an HTML table for the standard Leipzig gloss of a `Morpheme`.
        is_valid_word():        Checks if a SyntacticChain or SpeechAct constitutes a grammatically-recognized word in the language.
        lex():                  Get a word or morpheme which is understood in the language.
        pronounce():            Produce an `SpeechAct` from a `Morpheme`, `Word`, or `Sentence`.
        read():                 Ingest a sequence of letters of the alphabet understood by the language.
        show_leipzig():         Displays an HTML rendering of the standard Leipzig gloss of the input given.
        sound_out():            Give the phonetic transcription of a letter of the alphabet of a language.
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
        
        
        # # PRIMARY STRUCTS
        self.struct = struct
        
        ## post-process        
        for construct in ('mediolect', 'idiolect','grammar'):
            self.struct[construct] = self.struct[construct][list(schema[construct].keys())]

        
        

        
        
        # # ___ SUPERSTRUCTURAL DATA ___
        
        # Phonology
        self.phonology = self.struct['mediolect']\
            .query("IsPrimitive == 1")\
            .drop(['IsPrimitive', 'IsWord', 'IsPrototype', 'GlossText', 'GlossMorphemic', 'SyntaxRuleFormula'], axis=1)
        
        # Alphabet
        # self.alphabet = Alphabet(data=features['Alphabet']) if 'Alphabet' in features.keys() else None
           
        # Lexicon
        self.lexicon = self.struct['grammar'][['Marker','SyntaxRuleName','SemanticRuleName']]\
            .rename(columns={'Marker':'Token'})\
            .merge(self.struct['mediolect'], how='left', left_on='SyntaxRuleName', right_on='Marker')\
            .drop(['Marker','IsPrimitive', 'IsPrototype','Description','Comments'], axis=1)\
            .merge(self.struct['idiolect'][['Marker','SemanticRuleFormula']], how='left', left_on='SemanticRuleName', right_on='Marker')\
            .drop(['Marker'], axis=1)

        
        # Morphology       
        self.morphology = self.struct['mediolect']\
            .query("IsPrototype == 1")\
            .drop(['IsPrimitive', 'IsWord', 'IsPrototype'], axis=1)
        
        # Syntax       
        self.syntax = self.struct['mediolect']\
            .query("IsPrimitive == 0 & IsPrototype == 0 & IsPrototype == 0")\
            .drop([ 'IsPrimitive', 'IsWord', 'IsPrototype', 'GlossText', 'GlossMorphemic', 'Description', 'Comments'], axis=1)
        
        
        
        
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
        
        return(f"Language | {self.name}")
        
    
    
    
    # LINGUISTIC OBJECT DEFINITION
    
    def get_syntactic_feature(self, s: object):
        """Function to look up syntactic features with associated descriptor.
        
        Returns:
            Set of syntactic features.
        """
        ## Simple lookup of feature codes
        if isinstance(s, str):
            prototype_conditions = "IsPrototype == 1"
            return Feature(s, descriptor=self.struct['mediolect'].query(prototype_conditions).set_index('Marker').loc[s, 'Description'])
        ## Look up multiple feature codes as in a set
        elif isinstance(s, set):
            return set([self.get_syntactic_feature(phi) for phi in s])
        else:
            raise ValueError("Input must be string or set!")
    
    def parse_syntactic_rule(self, marker: str=None, form: str=None):
        """Parses a syntactic rule formula from a string like:
        
            "A -> B"
        
        Returns:
            Constituent, head, and rule objects.
            
        """
        
        ## if unspecified, assign a random marker name by default
        if not marker:
            marker = 'F_#' + random_string()
        
        
        antecedent, consequent = form.split(' -> ')
            
        ## Words, Morphemes
        if is_phonetic(antecedent):
            constituents = self.read_phonemes(antecedent) ## `Constituents`
            if re.search(r'\{.*\}', consequent): 
                consequent = set(consequent[1:-1].split(', '))
            head = self.get_syntactic_feature(consequent) ## `Head`
            syntactic_operation = 'concat'
            
            
        
        ## Rules
        else:
            
            c = consequent
            
            ## A -> B
            if re.search(r'^\w+$', antecedent):
                a = antecedent
                syntactic_operation = None   
                
                syntactic_feature_a = self.get_syntactic_feature(a)
                syntactic_feature_c = self.get_syntactic_feature(c)
                

                ## `Constituents`, `Head`
                constituents = tuple([syntactic_feature_a])
                head = syntactic_feature_c
            
            ## A + B-> C
            ## A B -> C
            elif re.search(r'(' + re.escape(_sign['agg']) + '|' + '(?<!,)\s' + ')', antecedent):

                
                if re.search(re.escape(_sign['agg']), antecedent):
                    a, b = antecedent.split(_sign['agg'])
                    syntactic_operation = 'agg'

                elif re.search(r'(?<!,)\s', antecedent):
                    a, b = re.split(r'(?<![,+>])\s', antecedent)
                    syntactic_operation = 'iso'
                    
                else:
                    raise ValueError(f"Invalid formula: {form}!")
                    
                ## constituent feature designators can be sets or sequences, these are inclusive of the features that can stand in their place
                if re.search(r'\{.*\}', a): 
                    a = set(a[1:-1].split(', '))
                if re.search(r'\{.*\}', b): 
                    b = set(b[1:-1].split(', '))
        

                syntactic_feature_a = self.get_syntactic_feature(a)
                syntactic_feature_b = self.get_syntactic_feature(b)
                syntactic_feature_c = self.get_syntactic_feature(c)
                
                
                constituents = (syntactic_feature_a, syntactic_feature_b)
                head = syntactic_feature_c
                
            else:
                raise ValueError(f"Invalid formula: {form}!")
            
                
        return SyntaxRule(marker=marker, formula=form, constituents=constituents, head=head, operation=syntactic_operation)    


    def parse_semantic_rule(self, marker: str=None, form: str=None):
        """Parses a semantic rule formula from a string like:
        
            "lambda x: Formula('_man', [Term(x)])"
        
        Returns:
            Rule object.
            
        """
        
        ## if unspecified, assign a random marker name by default
        if not marker:
            marker = 'G_#' + random_string()
            
        return SemanticRule(marker, form)
            
            
    # TEXT HANDLING
    
    def read_phonemes(self, text: str, system: str='XSAMPA', debug: bool=False) -> PhonemicSequence:
        """Parses a sequence of `Phoneme` objects from a phonetic text string like:
        
            '[m{n]' -> (<Phoneme> /m/, <Phoneme> /ae/, <Phoneme> /n/)
        
        Returns:
            A PhonemicSequence, or sequence of `Phoneme` objects.
            
        """
        
        if is_phonetic(text):
            
            text = text[1:-1]
            possible_phoneme_strings = [t[1:-1] for t in self.struct['mediolect'].query("IsPrimitive == 1").Marker.values]
            n_graphs = [t for t in possible_phoneme_strings if len(t) > 1]
            
            symbols = handle_n_graphs(text, n_graphs)

            if debug: print(symbols)
            result = [Phoneme(s) for s in symbols]
            
            return tuple(result)
            
            
        else:
            raise ValueError("Input must be a string of phonetic text enclosed in brackets [].")
     
    def read_letters(self, token: str) -> OrthographicSequence:
        """Reads a token string in as a sequence of letters.
        
        Returns:
            OrthographicSequence of `Letter` objects.
            
        """
        return tuple([Letter(char) for char in token])
    
       
    # LINGUISTIC STRUCTS
    
    def display_table(self, item: str):
        """Shows the "struct" dataset of patterns/rules adopted in a language
        
        Returns:
            Dataframe containing the various elements.
            
        """
        if item in self.struct.keys():
            display(self.struct[item])
        else:
            raise ValueError(item + " is not a recognized basic linguistic struct!")
      
    
    # LINGUISTIC OBJECT ACCESSORS
    
    def grammar_rule(self, id: str) -> GrammarRule:
        """Grabs a rule from the 'grammar' struct based on its lookup name, i.e. L0, L1, etc.
        
        Returns:
            `GrammarRule` object.
            
        Ex: eng.grammar_rule('L0')
            >>> <GrammarRule> F0 : G0
        
        """
        syntactic_rule_name = self.struct['grammar'].set_index('Marker').loc[id, 'SyntaxRuleName']
        semantic_rule_name = self.struct['grammar'].set_index('Marker').loc[id, 'SemanticRuleName']

        F = self.syntactic_rule(syntactic_rule_name)
        G = eval(semantic_rule_name) ## either G0 or G1

        return GrammarRule(id, F, G)
    
    def syntactic_rule(self, id: str) -> SyntaxRule:
        """Grabs a rule from the 'mediolect' struct based on its unique lookup name, i.e. F0, F1, etc.
        
        Returns:
            `SyntaxRule` object.
            
        Ex: eng.syntactic_rule('F0')
            >>> <SyntaxRule> Det CN -> NP
        
        """
        formula = self.struct['mediolect'].set_index('Marker').loc[id, 'SyntaxRuleFormula']
        
        return self.parse_syntactic_rule(id, formula)
        
    def semantic_rule(self, id: str) -> SemanticRule:
        """Grabs a rule from the 'idiolect' struct based on its unique lookup name, i.e. F0, F1, etc.
        
        Returns:
            `SemanticRule` object.
            
        Ex: eng.semantic_rule('F0')
            >>> <SemanticRule> Det CN -> NP
        
        """
        formula = self.struct['idiolect'].set_index('Marker').loc[id, 'SemanticRuleFormula']

        return self.parse_semantic_rule(id, formula)
        
    def get_lexeme(self, token: str=None, gloss: str=None, phonemic: str=None) -> object:
        """Accesses the lexicon of a given language. Instantiates a `Word` or `Morpheme` object based on some input as specified in lexicon.csv, i.e.
        
            token:      Standard identifier for the word consisting of a string of alphanumeric characters 
            gloss:      Morphological gloss following Leipzig convention
            phonemic:   Phonemic sequence of the word's pronunciation in X-SAMPA
        
        Returns:
            A `Word` or `Morpheme` object understood in the language.
            
        Ex: 
            eng = idio.load_builtin('demo')
            eng.get_lexeme('man')
            
            >>> <Word> man
        
        """
        
        
        # Base case: Input is a token string 
        if token:
            
            ## verify token has an entry in the lexicon
            try:
                assert token in self.lexicon.Token.values
            except:
                raise AssertionError(f"No valid lexeme associated with token string: `{token}`.")
            
            ## access lexicon
            lex = self.lexicon.set_index('Token')
            
            ## get syntactic rule, phonemes, features
            syntax_formula = lex.loc[token, 'SyntaxRuleFormula']
            syntax_rule = self.parse_syntactic_rule(token, syntax_formula)
            phonemes = syntax_rule.constituents
            features = syntax_rule.head
            
            ## get Morphemes from gloss strings
            gloss_text = lex.loc[token, 'GlossText']
            gloss_morphemic = lex.loc[token, 'GlossMorphemic']
            if pd.isna(gloss_morphemic):
                gloss_morphemic = gloss_text
            
            
            ## if lexicon entry contains a formula specifying some associated expression of semantic meaning, get this logical content as a python object
            exp = lex.loc[token, 'SemanticRuleFormula']
            semantics = 'lambda x: x' if pd.isna(exp) else exp ## I by default
                
            
            is_word = True if lex.loc[token, 'IsWord'] == 1 else False        
            morphemic_segments = gloss_morphemic.split('-')
            text_segments = gloss_text.split('-')
            
            ## if lexicon entry is a basic word, i.e. one containing only one morphemic segment
            if len(morphemic_segments) == 1:
                morphemes: MorphemicSequence = tuple([Morpheme(token, {features})])

            else:
                morphemes: MorphemicSequence = tuple([Morpheme(t, {features}) for t in text_segments])

            # Base case: Return `Word`
            if is_word:

                return Word(token, morphemes, {features})

            # Return `Morpheme`
            else:

                return Morpheme(token, {features})
        
        
        # TODO: Instructions for grabbing a word based on various other input types, i.e. grabbing a lexeme based on the following additional options of input:
        else:
            assert set(gloss, phonemic) != set(None)
            
            if gloss:
                pass
            elif phonemic:
                pass
            else:
                raise ValueError("Must specify some form of input.")
    
    
    def get_grammar_rule(self, token: str) -> GrammarRule:
        """Returns the `GrammarRule` associated with a given token as defined in this language.

        Parameters:
            token: The marker string of a `Lexeme` or `Morpheme`.

        Returns:
            The `GrammarRule` for the token.
        """
        lexeme_conditions = 'IsPrimitive == 1'
        gram = self.struct['grammar'].set_index('Marker').query(lexeme_conditions)
        L = gram.loc[token]
        F = L.SyntaxRuleName
        G = L.SemanticRuleName
        return GrammarRule(token, F=self.syntactic_rule(F), G=self.semantic_rule(G))

    def get_phonemes(self, lexeme: 'Lexeme') -> PhonemicSequence:
        """Returns the `PhonemicSequence` associated with a given `Lexeme` in this language.

        Parameters:
            lexeme: A `Lexeme` or `Morpheme` object.

        Returns:
            The sequence of `Phoneme` objects corresponding to the lexeme's pronunciation.
        """
        return self.get_grammar_rule(lexeme.token).syntactic_rule.constituents

    def get_features(self, lexeme: 'Lexeme') -> FeatureSet:
        """Returns the `FeatureSet` associated with a given `Lexeme` in this language.

        Parameters:
            lexeme: A `Lexeme` or `Morpheme` object.

        Returns:
            The set of syntactic features for the lexeme.
        """
        head = self.get_grammar_rule(lexeme.token).syntactic_rule.head
        return head if isinstance(head, set) else {head}

    def get_meaning(self, lexeme: 'Lexeme'):
        """Returns the semantic `Expression` associated with a given `Lexeme` in this language.

        Parameters:
            lexeme: A `Lexeme` or `Morpheme` object.

        Returns:
            The logical expression representing the lexeme's meaning.
        """
        return self.get_grammar_rule(lexeme.token).semantic_rule.expression

    def get_gloss(self, morpheme: 'Morpheme') -> tuple:
        """Returns the gloss strings associated with a given `Morpheme` in this language.

        Parameters:
            morpheme: A `Morpheme` object.

        Returns:
            A tuple of (gloss_text, gloss_morphemic).
        """
        lexeme_conditions = 'IsPrimitive == 1'
        gram = self.struct['grammar'].set_index('Marker').query(lexeme_conditions)
        L = gram.loc[morpheme.token]
        syntax_rule_name = L.SyntaxRuleName
        syn = self.struct['mediolect']
        gloss_text = syn.set_index('Marker').loc[syntax_rule_name, 'GlossText']
        gloss = syn.set_index('Marker').loc[syntax_rule_name, 'GlossMorphemic']
        gloss_morphemic = gloss_text if pd.isna(gloss) else gloss
        return (gloss_text, gloss_morphemic)

    def sound_out(self, _input: Letter) -> SpeechAct:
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
            
            output : SpeechAct = [pronunciation]
            
            return(output)
            
        else:
            raise TypeError("Unsupported type")

    def parse_syntax(self, _input: object) -> PhraseStructure:
        """Generates a `PhraseStructure` object given either a sequence of individual `SyntacticObject` objects or a stribng of text containing the tokens corresponding to them.
        """
        syntax = self.struct['syntax'].query('IsPrimitive == 0').set_index('Tag')
        
        if isinstance(_input, str):
            pass
        elif isinstance(_input, tuple):
            if {type(s) for s in _input} == {Word}:
                
                chain = _input
                print(chain)
                
            else:
                raise ValueError("Sequence contains objects of invalid type!")
        else:
            raise ValueError("Invalid input type!")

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
            A SyntacticChain of `SyntacticObject` objects.
            
        """
        
        tokens = _input.split(' ') # separate tokens by spaces
        token_gloss_sequences = [w.split('-') for w in tokens]
        
        _LEXEME_MORPHOCONSTRUCTS_ = [l.morphemes for l in self.lexicon._data.LexemeObject.values]
        _LEXEME_MORPHOCONSTRUCTS_DICT_ = {row.Gloss: row.LexemeObject.morphemes for key, row in self.lexicon._data.iterrows()}
        
        
        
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
                
                
                search_lexicon_result = self.lexicon._data[self.lexicon._data.Gloss == '-'.join([m.gloss for m in morpho_construct])]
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
        words = [Word(token, [], set()) for token in tokens if self.is_valid_word(token)]
        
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
        # TODO: replace with SpellingAlphabet.spell() from orthography extension
        obj_lang_line = (_input.token or _input.marker) if _input != self.morphology.get('0') else _NULL_
        phonetic_line = ''.join([p.ipa for p in self.pronounce(_input)]) if _input != self.morphology.get('0') else _NULL_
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




# # # UPDATE SEMANTICS # # #

class Proposition:
    """A propositional content unit wrapping a logical expression.

    **May 2026: Updated to be compatible with logical constructs from the NLTK semantic logic module.
    See https://www.nltk.org/howto/logic.html for documentation.

    Attributes:
        expression: A logical expression — a `utils.logic.Expression`,
                    an `nltk.sem.logic.Expression`, or a callable (e.g. a lambda).
                    
    """

    def __init__(self, expression: Union[Expression, NLTKExpression, Callable]):
        if not (isinstance(expression, (Expression, NLTKExpression)) or callable(expression)):
            raise TypeError(
                f"expression must be a utils.logic.Expression, "
                f"nltk.sem.logic.Expression, or callable, got {type(expression).__name__}"
            )
        self.expression = expression

    def __repr__(self) -> str:
        return f"Proposition | ⊢ {self.expression}"


class InformationState:
    """An information-state (σ) defined by some subjective domain of logical entities and propositional content intuited at time t.
    
    Attributes:
        _id:            Unique identifier for the information-state.
        model:          The semantic model supplying contextual logical content to the information-state.
        time:           The moment in time at which the information-state is intuited.
        domain:         The so-called "subjective domain" of all logical entities accessible to the information-state.
        topic:          The domain of focus containing only those topic-relevant logical entities.
        propositions:   All atomic expressions asserted as true in the information-state.
        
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
                
        
        return(f"InformationState | t = {self.time}, D = {{{', '.join(dom)}{elipses_1}}}, T = {{{', '.join([str(x) for x in top])}{elipses_top}}}, {chr(int('0393', 16))} = {{{', '.join(prop)}{elipses_2}}}  (#{self._id})")
    
    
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

    def update(self, proposition: Proposition):
        #TODO:Here, I want to add the proposition being added to self.propositions if there is no abstraction in the expression. Else, the abstract must be applied to an object in the self.domain. Either that, or an object must be created. This should be an object in the opic if one is defined, else, I am not yet sure how to determine which object should be the argument. Ordinarily, the human faculty of reason assumes this.
        pass


#TODO: Implement InformationState.update()
class Update:
    """An update (δ) on an information-state bearing some meaningful content, for example, a sentence in a language affording a propositional import of information in context.

    Attributes:
        content:    The meaningful content of the update — a `Proposition`, or `None`.
    """

    def __init__(self, content: Union[None, Proposition] = None):
        self.content = content

    def apply(self, sigma: 'InformationState') -> 'InformationState':
        """Applies this update to an information-state, returning the resulting information-state.

        Parameters:
            sigma: The information-state to update.

        Returns:
            The updated `InformationState`.
        """
        return sigma.update(self.content)


class Program:
    """A dynamic-semantic update progam (Π); a rule-governed sequence of successive information-state updates. 

        Π = {Σ, Δ}

    Attributes:
        InformationSpace:   The ordered sequence of information-states traversed by the program.
        FunctionSpace:      The ordered sequence of propositions driving each update step.
    """

    def __init__(self, InformationSpace: List[InformationState], FunctionSpace: List[Update]):
        self.InformationSpace = InformationSpace
        self.FunctionSpace = FunctionSpace


# ** Linguistic Utilities ** #

def is_utterance(_input: list) -> bool:
    """Checks whether input is an SpeechAct, i.e. an ordered sequence of `Phoneme` objects.
    
    Parameters:
        _input: Sequence to check

    Returns:
        `True` if input is an SpeechAct, `False` otherwise
    """
    return(set([isinstance(s, Phoneme) for s in _input]) == {True})
     
def is_syntactic_chain(_input: list) -> bool:
    """Checks whether input is a SyntacticChain, i.e. an ordered sequence of `SyntacticObject` objects.
    
    Parameters:
        _input: Sequence to check

    Returns:
        `True` if input is an SpeechAct, `False` otherwise
    """
    return(set([isinstance(s, SyntacticObject) for s in _input]) == {True})
        
def is_lexemic_sequence(_input: list) -> bool:
    """Checks whether input is an ordered sequence of lexemes, i.e. whole words and/or morphemes.
    
    Parameters:
        _input: Sequence to check

    Returns:
        `True` if input is a valid lexemic sequence, `False` otherwise
    """
    return(set([isinstance(s, Lexeme) for s in _input]) == {True})  
    
def is_phonetic(_input: str) -> bool:
    """Checks whether input is a string of phonetic text.
    
    Parameters:
        _input: Text to check

    Returns:
        `True` if input is a valid string ofphonetic text, `False` otherwise
    """
    # Regex pattern for phonetic text
    __phonetic__ = r'^\[.*\]$'
    
    if re.search(__phonetic__, _input):
        return True
    else:
        return False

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
    
def load(path: str, name: str='English (Demo)') -> Language:
    """Loads a `Language` corresponding to a semantic model defined by a JSON file.
    
    Expected configuration files:

        idiolect.csv        The set of private objects associated with language-use.
        mediolect.csv       The set of public objects common to a language-community.
        grammar.csv         The system of association of idiolectic and mediolectic rules constituting a language.

    Produces the following tables:
        phonology.csv       The system of phonemes in the language.
        grammar.csv         The system of syntactic-semantic update-rule correspondences in the language.
        syntax.csv          Phrase/feature patterns for clauses and phrases.
        lexicon.csv         Lexical entries (lemmas/morphemes) with POS/gloss/pronunciation.
        alphabet.csv        Orthography/phoneme mapping with Unicode forms.
        
    * = Required
        
    """
    
    # preprocess - drop '/' from end
    path = path[:-1] if path[-1] == '/' else path
    
    # get struct directory contents
    dir = listdir(f'{path}/struct/')
    ##DEBUG##
    # print(dir)
    
    # check all necessary components present
    assert 'mediolect.csv' in dir
    assert 'idiolect.csv' in dir
    assert 'grammar.csv' in dir
    
    # load datasets
    mediolect = pd.read_csv(f'{path}/struct/mediolect.csv').reset_index(names='_publicDID')
    idiolect = pd.read_csv(f'{path}/struct/idiolect.csv').reset_index(names='_privateDID')
    grammar = pd.read_csv(f'{path}/struct/grammar.csv').reset_index(names='_grammarDID')

   
    # instantiate and return `Language` object
    return Language({
        'mediolect':    mediolect,
        'idiolect':     idiolect,
        'grammar':      grammar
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
        "demo": {
            "type": "Language",
            "args": {"name": "English (Demo)"}
        },
        "socrates": {
            "type": "InformationState",
            "args": {}
        },
        "alphabet": {
            "type": "Alphabet",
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
    elif _type == 'Alphabet':
        csv_path = f"{dir}/../language/demo/ortho/alphabet.csv"
        data = pd.read_csv(csv_path, dtype=str).fillna('')
        return Alphabet(data)
    else:
        return None
            
    # except:
        # raise ValueError(f"Item {item} not recognized.")
