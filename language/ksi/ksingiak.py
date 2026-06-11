
import re
import sys
import os
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))
import idio
from utils.idio import *


# Adjust `matplotlib` parameters
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Helvetica"
})

# `pandas` options
pd.options.mode.chained_assignment = None  




# Title Card (generated at https://www.asciiart.eu/image-to-ascii)
__title_card__ = '''
                                  ....                                   
                          ..-#@@@%%%%@@@@@@+:.                           
                         =@@:            :@@@@@:                         
                      .*%-                  -@@@@=                       
                     -@:              .:=+:.  +@@@%..                    
                    #+.              =:   .**. :@@@@:                    
                   %=               -.      %:  :@@@@:                   
                  =%.     .=%@#:    -=     .@.   -@@@@.                  
                 .@.   .#@@@@@@@=.   =%=-=#%.    .%@@@#.                 
                 :@. .*@@@@@@@@.                  =@@@@.                 
                 =%  *@@@@@@@@@.                  -@@@@.                 
                 -%..@@@@@@@@@@*.                 -@@@@.                 
                 .@..@@@@@@@@@@@@@@@@+.           +@@@@.                 
                  %=.%@@@@@@@@@@@@@@@@@-         .@@@@:                  
                  .@::@@@@@@@@@@@@@@@@@%         #@@@#                   
                  .*%##%%@@@@@@@@@@@@@@#       .%@@@#                    
                .+#%%%%%%%%@@@@@@@@@@@%.      -@@@@+                     
                :#%%%%%%%%%@@@@@@@@@@:      +@@@@#.                      
                .#%%%%%%%%%*:..--:.    .:+@@@@@#..                       
                  -%%%%%%= :@@@@@@@@@@@@@@@@#.                           
                               .:=++*+=-:.                               

  

                              ==============
                              ** ksingiak **
                              ==============

                          created by Cameron White
                          
                          
    '''


# Template for personal pronoun gloss strings (matches '1sg.ERG', '1pl.INCL.ABS', etc.)
_PRONOUN_GLOSS_ = '^\d[a-z]{2}(\.[A-Z]{4})?\.[A-Z]{3}$'



 
class OntologicalPrimitive(Morpheme):
    """Ontologically foundational concepts which characterize their primary characteristics in a highly general way. Inherits attributes and methods from the `Morpheme` class.

    Attributes:
        domainCode (`str`):             Short form of Developmental Cognitive Domain associated with the ontological primitive.
        domainDescription (`str`):      Long form of Developmental Cognitive Domain associated with the ontological primitive.
        supercategory (`str`):          Ontological supercategory associated with the ontological primitive.
        category (`str`):               Name of the ontological category pertaining to the ontological primitive.
        morphological_category(`str`):  Semantic-Conceptual Framework class designation.
        
    """
    
    def __init__(self, id: int, gloss: str, spelling: str, descr: str, domainCode: str, domainDescription: str, supercategory: str, category: str, features: str, exp: str):
        """Initializes an `OntologicalPrimitive` object.

        Parameters:
            domainCode, domainDescription, supercategory, category: Attributes peculiar to the ontological primitive class of morphemes. Read in directly from morphological datasets.
            
        """
        # Initialize object based on passed arguments
        super().__init__(id, gloss, spelling, descr, features)
        self.domainCode = domainCode
        self.domainDescription = domainDescription
        self.supercategory = supercategory
        self.category = category
        
        if isinstance(exp, str):
            self.function = tuple([logic.Abstract(x) for x in exp.split('; ')])
            
        
        # Set Semantic-Conceptual Framework morphological category
        self.morphological_class = 'Ontological Primitive'
        self.morphological_class_id = 1
        
        
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the morpheme.

        Returns:
            The standard string representation of the morpheme.
        """
        
        return(f'<OntologicalPrimitive> `{self.gloss}-`')
    
class DialecticPrimitive(Morpheme):
    """Concepts which by nature stand in logical relation to other properties and serve to refine the specific aspects of meaning being conveyed, existing as a grouping of two directions of opposing and interacting forces or elements which become resolved, supported, or superceded in some way in their contradiction to one another.

    Attributes:
        vq (`str`):                     Vowel-quality set associated with the dialectic primitive conceptual group.
        moment (`str`):                 Moment of the broader dialectic conceptual progression associated with the dialectic primitive conceptual group. Options are THETIC [m(+)], ANTITHETIC [m(-)], and SYNTHETIC [m(+/-)].
        neural_schema (`str`):          Neural schema associated with the ontological primitive.
        morphological_category(`str`):  Semantic-Conceptual Framework class designation.
   
    """
    
    def __init__(self, id: int, gloss: str, spelling: str, descr: str, vq: str, moment: str, neural_schema: str):
        """Initializes a `DialecticPrimitive` object.

        Parameters:
            vq, moment, neural_schema: Attributes peculiar to the dialectic primitive class of morphemes. Read in directly from morphological datasets.
        """
        # Initialize object based on passed arguments
        super().__init__(id, gloss, spelling, descr, features=None)
        self.vq = vq
        self.moment = moment
        self.neural_schema = neural_schema
        
        # Set Semantic-Conceptual Framework morphological category
        self.morphological_class = 'Dialectic Primitive'
        self.morphological_class_id = 2
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the morpheme.

        Returns:
            The standard string representation of the morpheme.
        """
        
        return(f'<DialecticPrimitive> `-{self.gloss}-`')

class FunctionalTag(Morpheme):
    """Terminal morphemes which establish a complete, grammatically functional word as introducing a logical update on an information-state, and thus a specific particular state of affairs within \emph{context}-space.

    Attributes:
        syntactic_class (`str`):        Syntactic Class associated with the functional tag.
        gloss_long (`str`):             Long form of gloss associated with the functional tag.
        morphological_category(`str`):  Semantic-Conceptual Framework class designation.
        
    """
    
    def __init__(self, id: int, gloss: str, spelling: str, descr: str, syntactic_class: str, features: str,  gloss_long: str, references: str, exp: str):
        """Initializes an `OntologicalPrimitive` object.

        Parameters:
            syntactic_class, gloss_long: Attributes peculiar to the functional tag class of morphemes. Read in directly from morphological datasets.
        """
        # Initialize object based on passed arguments
        super().__init__(id, gloss, spelling, descr, features)
        self.syntactic_class = syntactic_class # (ksingiak-specific: The syntactic class or category of all words marked by this tag)
        self.gloss_long = gloss_long
        
        if isinstance(exp, str):
            self.function = tuple([logic.Abstract(x) for x in exp.split('; ')])
            
        
        # Set Semantic-Conceptual Framework morphological category
        self.morphological_class = 'Functional Tag'
        self.morphological_class_id = 3
        
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the morpheme.

        Returns:
            The standard string representation of the morpheme.
        """
        
        return(f'<FunctionalTag> `-{self.gloss}`') 


class KsingiakAlphabet(idio.Alphabet):
    """Extension of :class:`idio.Alphabet` that adds orthographic spelling support
    for ksingiak lexemes.

    Attributes:
        Inherits all attributes from :class:`idio.Alphabet`.

    Methods:
        spell():    Spell out a ``Morpheme``, ``Lexeme``, or ``Word``, resolving
                    digraphs, trigraphs, and non-standard characters against this
                    alphabet's letter inventory.
    """

    def spell(self, _input, casing='lower', fmt='str'):
        """Spells out a ``Morpheme``, ``Lexeme``, or ``Word`` using this alphabet.

        Parameters:
            _input:     Object to be spelled out.
            casing:     ``{'lower', 'upper', 'title'}``, default ``'lower'``.
            fmt:        ``{'str', 'Letter'}``, default ``'str'``.

        Returns:
            A string or list of ``Letter`` objects representing the orthographic form.
        """
        if isinstance(_input, idio.Morpheme):
            content = _input._input_content
            _DIGRAPHS_    = [f'{l.lower}(?!ʼ)' for l in self.letters.values() if l.is_digraph()]
            _TRIGRAPHS_   = [l.lower for l in self.letters.values() if l.is_trigraph()]
            _NONSTANDARD_ = [l.lower for l in self.letters.values() if l.is_nonstandard()]

            found_multichar = []
            for substring in (_TRIGRAPHS_ + _DIGRAPHS_):
                if re.search(substring, content):
                    s = re.search(substring, content).group()
                    found_multichar.append(s)
                    content = re.sub(s, '_' + s + '_', content)

            letter_refs = [r for r in content.split('_') if len(r) > 0]
            letter_refs = [j for sub in [list(r) if r not in found_multichar else [r] for r in letter_refs] for j in sub]
            letter_refs = [r if r not in _NONSTANDARD_ else [a.ref for a in self.letters.values() if a.lower == r][0] for r in letter_refs]

            letters = [self.get(r) if r != idio._NULL_ else idio._NULL_ for r in letter_refs]

            if fmt == 'str':
                glyphs = [l for l in letters if l != idio._NULL_]
                if casing == 'lower':
                    return ''.join(l.lower for l in glyphs)
                elif casing == 'upper':
                    return ''.join(l.upper for l in glyphs)
                elif casing == 'title':
                    parts = [l.lower for l in glyphs]
                    return parts[0].upper() + ''.join(parts[1:]) if parts else ''
                else:
                    raise KeyError(f"Unsupported casing: <{casing}>")
            elif fmt == 'Letter':
                return letters
            else:
                raise KeyError(f"Unsupported output format: <{fmt}>")

        elif isinstance(_input, idio.Lexeme):
            return ''.join([self.spell(m) for m in _input.morphemes])

        elif isinstance(_input, idio.Word):
            return '###'

        else:
            raise TypeError(f"Unsupported type: {type(_input)}")


# ===== Module-Level Functions


## TODO: Function to parse Word objects from a string
## TODO: Function to predict morphological sequence from an english word  

def load(dir: str='../data', verbose: bool=False) -> Language:
    """Function to adopt ksingiak as a language, instantiating a formal grammar and dynamic 
    update-semantic system in memory, along with the prerequisite standard phonemic and 
    morphological inventory, and lexicon.
    
    Parameters:
        dir: Path to location of data files substantiating the language model.
        verbose: Whether or not to display model load info.

    Returns:
        A Language object serving as a language model.
    """
    if verbose: print(__title_card__)
    
    # --- Ingest Datasets
    
    ## PHONOLOGY/ORTHOGRAPHY
    if verbose: print("> Loading phonological and orthographic data...", end="")
    data_phonemic_inventory = pd.read_excel(f'{dir}/phonology.xlsx', sheet_name='DimPhoneme') # Phonemic Inventory
    data_orthography = pd.read_excel(f'{dir}/alphabet.xlsx', sheet_name='DimCharacter') # Orthography
    if verbose: print("Complete!")
    
    ## MORPHOLOGY
    if verbose: print("> Loading morphologic data...", end="")
    ontological_primitives = pd.read_excel(f'{dir}/ontological-primitives.xlsx', sheet_name='DimOntologicalPrimitive') # Ontological Primitives
    dialectic_primitives = pd.read_excel(f'{dir}/dialectic-primitives.xlsx', sheet_name='DimDialecticPrimitive') # Dialectic Primitives
    functional_tags = pd.read_excel(f'{dir}/functional-tags.xlsx', sheet_name='DimFunctionalTag') # Functional Tags
    # - Morpho-semantics
    cog_domains = pd.read_excel(f'{dir}/ontological-primitives.xlsx', sheet_name='DimCognitiveDomain') # Developmental Cognitive Domains
    if verbose: print("Complete!")
    
    ## LEXICON
    if verbose: print("> Loading lexical data...", end="")
    data_lexicon = pd.read_excel(f'{dir}/lexicon.xlsx', sheet_name='DimLexeme')
    if verbose: print("Complete!")
    
    ## SYNTAX/SEMANTICS
    if verbose: print("> Loading syntactic and semantic data...", end="")
    data_syntax = pd.read_excel(f'{dir}/grammar.xlsx', sheet_name='DimSyntacticRule')
    data_semantics = pd.read_excel(f'{dir}/grammar.xlsx', sheet_name='DimSemanticRule')
    data_update_rules = pd.read_excel(f'{dir}/grammar.xlsx', sheet_name='FactUpdateRule')
    if verbose: print("Complete!")
    
    

    # --- Build language model object
    if verbose: print("\n> Building language model...", end="")
    L = Language(
        features={
            'Phonology':                data_phonemic_inventory,
            'Alphabet':                 data_orthography,
            # 'Morphology': {
                # 'OntologicalPrimitive':             data_ontological_primitives,
                # 'DevelopmentalCognitiveDomain':     data_cognitive_domains,
                # 'DialecticPrimitive':               data_dialectic_primitives,
                # 'FunctionalTag':                    data_functional_tags,
            # },
            # 'Lexicon':                  data_lexicon,
            'Syntax':                   data_syntax,
            'Semantics':                data_semantics,
            'UpdateRules':              data_update_rules
        }
    )
    
    
    # Semantic-Conceptual Framework categories
    _FRAMEWORK_ = {
        1: 'Ontological Primitive',
        2: 'Dialectic Primitive',
        3: 'Functional Tag',
    }
    
    # [[1]] Ontological Primitives
    df_01_special_cols = ['SuperCategory','CategoryName','_cogDomainDID','CognitiveDomainCode','MorphemeSyntacticFeatures','CognitiveDomainDescription','ReferencesDescription'] # Differentiating features for ontological primitives to be brought in as columns
    
    df_01 = ontological_primitives.merge(cog_domains, how='left', on='_cogDomainDID') # Join DimOntologicalPrimitive and DimCognitiveDomain tables
    
    ## ----- DEBUGGING
    ## display(df_01)
    
    for key, row in df_01.iterrows(): # For each dataset record...
        _morphemeDID, _domainID, _supercat, _cat, _content, _gloss, _features, _exp, _usage, _references, _domainCode, _domainName = row.values # Read in the user-defined and merged features as individual objects
        m = OntologicalPrimitive(_morphemeDID, _gloss, _content, _usage, _domainCode, _domainName, _supercat, _cat, _features, _exp) # Create an `OntologicalPrimitive` object
        L.morphology.morphemes[_gloss] = m # Assign this object to the morphological inventory
        df_01.loc[key, 'MorphemeObject'] = m # Assign this object to the dataset
    
    df_01['_morphemeClassDID'] = 1 # Assign Semantic-Conceptual Framework Class unique identifier
    df_01['MorphemeClass'] = _FRAMEWORK_[1] # Assign Semantic-Conceptual Framework Class name
    
    df_01 = df_01[list(L.morphology._BASE_SCHEMA_.keys()) + df_01_special_cols] # Re-order columns
    
    ## ----- DEBUGGING
    ## display(df_01)
           
    self._data_ = pd.concat([self._data_, df_01]) # Concatenate to main datastructure
    
    
        
        
    # [[2]] Dialectic Primitives
    
    df_02_special_cols = ['_conceptGroupDID','MorphemeInitial','VQ', 'MomentType', 'NeuralSchemaDescription','ReferencesDescription'] # Differentiating features for ontological primitives to be brought in as columns
    
    df_02_input = dialectic_primitives.copy() # Use DimDialecticPrimitive table as sole datasource
    data = [] # Create a working dataset for populating data at the individual dialectic primitive concept level
    
    def add_moment(df, *args):
        df.append([*args])
        
    
    _id = 2000 # start all _morphemeDIDs at 2001 for dialectic primitives
    for key, row in df_02_input.iterrows(): # For each dataset record...
        _conceptGroupDID, _init, _vq, _glossThetic, _contentThetic, _glossAntithetic, _contentAntithetic, _glossSynthetic, _contentSynthetic, _usage, _references, _neuralSchema, _notes = row.values # Read in the user-defined features as individual objects
        
        # m(+): Thetic Conceptual Moment
        _id = _id + 1 # increment _morphemeDID counter
        m = DialecticPrimitive(_id, _glossThetic, _contentThetic, _usage, _vq, 'THETIC', _neuralSchema) # Create a `DialecticPrimitive` object
        self.morphemes[_glossThetic] = m # Assign this object to the morphological inventory
        add_moment(data, _id, _glossThetic, _contentThetic, _usage, m, _conceptGroupDID, _init, _vq, 'THETIC', _neuralSchema, _references) # add all data points to the record in the working dataset corresponding to this concept
        
        # m(-): Antithetic Conceptual Moment
        _id = _id + 1 # increment _morphemeDID counter
        m = DialecticPrimitive(_id, _glossAntithetic, _contentAntithetic, _usage, _vq, 'ANTITHETIC', _neuralSchema) # Create a `DialecticPrimitive` object
        self.morphemes[_glossAntithetic] = m # Assign this object to the morphological inventory
        add_moment(data, _id, _glossAntithetic, _contentAntithetic, _usage, m, _conceptGroupDID, _init, _vq, 'ANTITHETIC', _neuralSchema, _references) # add all data points to the record in the working dataset corresponding to this concept
        
        # m(+/-): Synthetic Conceptual Moment
        _id = _id + 1 # increment _morphemeDID counter
        m = DialecticPrimitive(_id, _glossSynthetic, _contentSynthetic, _usage, _vq, 'SYNTHETIC', _neuralSchema) # Create a `DialecticPrimitive` object
        self.morphemes[_glossSynthetic] = m # Assign this object to the morphological inventory
        add_moment(data, _id, _glossSynthetic, _contentSynthetic, _usage, m, _conceptGroupDID, _init, _vq, 'SYNTHETIC', _neuralSchema, _references) # add all data points to the record in the working dataset corresponding to this concept
    
    ## ----- DEBUGGING
    ## print(data)
    
    df_02 = pd.DataFrame(data, columns=['_morphemeDID', 'Gloss', 'MorphemeContentInput', 'UsageDescription', 'MorphemeObject', '_conceptGroupDID', 'MorphemeInitial', 'VQ', 'MomentType', 'NeuralSchemaDescription', 'ReferencesDescription']) # Create `df_02` utilizing the concept-level features already ingested from the data
        
    df_02['_morphemeClassDID'] = 2 # Assign Semantic-Conceptual Framework Class unique identifier
    df_02['MorphemeClass'] = _FRAMEWORK_[2] # Assign Semantic-Conceptual Framework Class name
    
    df_02 = df_02[list(_BASE_SCHEMA_.keys()) + df_02_special_cols] # Re-order columns
    
    self._data_ = pd.concat([self._data_, df_02]) # Concatenate to main datastructure
    
    ## ----- DEBUGGING
    ## display(df_02)
    ## display(self._data_)
     

    
    # [[3]] Functional Tags
    df_03_special_cols = ['SyntacticClass','MorphemeSyntacticFeatures','GlossLongForm','ReferencesDescription'] # Differentiating features of functional tags to be brought in as columns
    
    df_03 = functional_tags.copy() # Use DimFunctionalTag table as sole datasource
    
    ## ----- DEBUGGING
    ## display(df_03)
    
    for key, row in df_03.iterrows(): # For each dataset record...
        _morphemeDID, _content, _syntactic_class, _features, _exp, _gloss, _gloss_long, _usage, _references, _notes = row.values # Read in the user-defined features as individual objects
        m = FunctionalTag(_morphemeDID, _gloss, _content, _usage, _syntactic_class, _features, _gloss_long, _references, _exp) # Create a `FunctionalTag` object
        self.morphemes[_gloss] = m # Assign this object to the morphological inventory
        df_03.loc[key, 'MorphemeObject'] = m # Assign this object to the dataset
    
    df_03['_morphemeClassDID'] = 3 # Assign Semantic-Conceptual Framework Class unique identifier
    df_03['MorphemeClass'] = _FRAMEWORK_[3] # Assign Semantic-Conceptual Framework Class name
    
    df_03 = df_03[list(_BASE_SCHEMA_.keys()) + df_03_special_cols] # Re-order columns
    
    ## ----- DEBUGGING
    ## display(df_03)
           
    self._data_ = pd.concat([self._data_, df_03]) # Concatenate to main datastructure
    
    
    
    # # [[4]] Morpho-Semantics
    
    # # Keep only entries with 'IsActive' feature set to 1
    # self.morphosemantics = morpho_semantics[morpho_semantics.IsActive==1]\
        # .drop(['IsActive', 'NOTES'], axis=1) # Morpho-Semantic Data

    # morpheme_cols = ['_morphemeDID','_morphemeClassDID', 'MorphemeClass', 'Gloss', 'MorphemeContentInput', 'MorphemeObject']
    # self.morphosemantics = self.morphosemantics.merge(self._data_[morpheme_cols], how='left', on='_morphemeDID')
    
    
    # TODO: For each lexeme in the  lexicon, get the morphemes and assign them to it
    # This is a unique feature of ksingiak
    L.lexicon = Lexicon(L, data=data_lexicon)
    for key, lexeme in L.lexicon.lexemes.items():
        L.lexicon.lexemes[key].morphemes = [L.morphology.get(m) for m in item.gloss.split('-')] 
    
    
   

    
    if verbose: print("Model ready for use.")
   
    return(L)

    

    

# TODO: Modify this to use generalized morphophonemic/morphosyntactic rules instead
def is_valid_word(self, _input) -> bool:
    """Checks if the input is a valid word in the language.
    
    Parameters:
        _input: `SyntacticChain` or `Utterance` either constituting or not constituting a word
    
    Returns:
        `True` if yes, `False` if not.
        
    """
    
    # if SyntaxObject
    if is_morphological_construct(_input):
        
        morphemes = flatten_list([s.morphemes if isinstance(s, Lexeme) else s for s in _input])
        id_string = ''.join([str(m.morphological_class_id) for m in morphemes])
        
        ## ----- DEBUGGING
        ## print(id_string)
        
        if re.search(r'1{1,2}2*3', id_string):
            return(True)
        else:
            return(False)
    
    # if Utterance
    elif is_utterance(_input):
        print('Need to code this part still')
        return(True)
        
    else:
        return(False)
            
     
    
    
