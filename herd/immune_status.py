import pandas

immune_statuses = (
<<<<<<< HEAD
    'maternal_immunity', 'susceptible',
    'infectious', 'carrier_1', 'carrier_2',
    'recovered', 'lost_immunity'
=======
    'maternal_immunity', 'susceptible', 'infectious', 'carrier',
    'recovered_true',       # Apparent     antibodies and true     antibodies
    'recovered_false',      # Apparent     antibodies and true not antibodies
    'lost_immunity_true',   # Apparent not antibodies and true     antibodies
    'lost_immunity_false',  # Apparent not antibodies and true not antibodies
>>>>>>> cae70c6ee7b2c16fa80d1e0fcd792cbf63ffc4c1
)

dtype = pandas.CategoricalDtype(immune_statuses, ordered=True)

# The immune statuses that are infected, i.e. have pathogen
<<<<<<< HEAD
#infected = frozenset({'exposed', 'infectious', 'carrier'})
infected = frozenset({'infectious', 'carrier_1', 'carrier_2'})
=======
infected = frozenset({'infectious', 'carrier'})
>>>>>>> cae70c6ee7b2c16fa80d1e0fcd792cbf63ffc4c1
assert infected.issubset(immune_statuses)

# The immune status of mothers that have offspring into 'maternal_immunity'.
# Mothers with all other immune statues have offspring into 'susceptible'.
have_offspring_to_maternal_immunity = frozenset({
    'carrier_1',
    'carrier_2',
    'recovered', 
})
assert have_offspring_to_maternal_immunity.issubset(immune_statuses)

birth_immune_status = {
    immune_status: ('maternal_immunity'
                    if immune_status in have_offspring_to_maternal_immunity
                    else 'susceptible')
    for immune_status in immune_statuses
}
