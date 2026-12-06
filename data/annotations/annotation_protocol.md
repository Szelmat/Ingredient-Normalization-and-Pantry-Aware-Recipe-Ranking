# Annotation protocol
The rules below were decided by the author while hand-labeling the 100 recipes of the extraction sample
(2026-10-28 to 2026-11-14), wherever TASTEset's conventions were unclear, inconsistent or missing. Each rule was
checked against the closest TASTEset precedents, which are cited with it.

## Dimensions (sizes of pans, crusts, cuts)

Label a dimension as `QUANTITY` + `UNIT`, the same way as an amount, not as `PHYSICAL_QUALITY`.
Whether it is a size or an amount is decided after extraction, not during annotation:
if an ingredient has a count and also a `QUANTITY` + length unit (`inch`, `in`, `cm`, ...), the length is read as a size.

Reason: "number + unit" is one of the most common patterns in TASTEset, so a model will tag it as `QUANTITY` + `UNIT`
whatever its role. TASTEset labels sizes inconsistently: the same phrase is `QUANTITY` + `UNIT` in
`6 flour tortillas (6 inch)` and `PHYSICAL_QUALITY` in `8 tortillas (6-inch, warmed)`, both about equally often.
Gold labels using `PHYSICAL_QUALITY` would mostly penalise the model for a distinction the training data does not
teach consistently. Cutting instructions stay `PROCESS`, as in TASTEset (`cut into 1/2-inch strips`).

Keep the count and the size as separate spans. "count, then size, then item" is not a range:

| Line | Labels |
|---|---|
| `1 9-inch pie crust` | `1` QUANTITY, `9` QUANTITY, `inch` UNIT, `pie crust` FOOD |
| `1 -9 inch pie crust` | same as above (the `-` is a scraping leftover, not "1 to 9") |
| `35 (4 1/2 inch) corn tortillas` | `35` QUANTITY, `4 1/2` QUANTITY, `inch` UNIT, `corn tortillas` FOOD |

Only label something as a range (one `QUANTITY` span such as `5 to 6`) when both numbers describe the same thing.

## Contents of a mix or blend

When a line names a mix, blend or medley and then lists what it contains, label the mix as `FOOD` and each listed
component as a separate `EXAMPLE` span, not as `FOOD`. Words describing the components (e.g. `chopped`) get their
usual label.

| Line | Labels |
|---|---|
| `1 (10-oz.) pkg. frozen seasoning blend (chopped bell pepper, onion, and celery)` | `1` QUANTITY, `10` QUANTITY, `oz.` UNIT, `pkg.` UNIT, `frozen` PHYSICAL_QUALITY, `seasoning blend` FOOD, `chopped` PROCESS, `bell pepper` EXAMPLE, `onion` EXAMPLE, `celery` EXAMPLE |

Reason: the components are not separate ingredients of the recipe. As `FOOD` they would be extracted as three extra
ingredients; as `EXAMPLE` they are kept out of the ingredient list but still recorded. Closest TASTEset precedents:
`seasoning mix (Italian, Cajun, Greek, BBQ rub, Steak Spice or your favourite)` (recipe 425, each item a separate
`EXAMPLE`) and `assorted fresh vegetables ((such as onion, bell pepper, broccoli florets and asparagus))` (recipe 159).
A model may still predict `FOOD` for the components; that is expected and only matters if they end up counted as
ingredients.

This does not apply to extra ingredients a mix needs, e.g. `cake mix (Ingredients to prepare, usually oil or butter,
eggs and water)` (recipe 928): those are real ingredients and stay `FOOD`.

## Category tags after the ingredient

Some lines end with a word naming the food group or store section the ingredient belongs to (`dairy`, `produce`,
`meat`, ...), left over from a shopping-list or database export rather than written by the recipe author. Leave this
word unlabeled and keep it out of the `FOOD` span.

| Line | Labels |
|---|---|
| `2 cups sour cream dairy` | `2` QUANTITY, `cups` UNIT, `sour cream` FOOD (`dairy` unlabeled) |

Reason: the tag says nothing about the ingredient itself. Inside the `FOOD` span it would block matching
`sour cream dairy` to "sour cream", and labeling it `DIET` would misread a grouping as a dietary property. TASTEset has
no such tags. The closest precedent is `4 tablespoons sour cream, recipe said dollops`, where the trailing note is left
unlabeled. A model may still merge the tag into `FOOD` (nouns after a food usually are, e.g. `pickle relish`) or tag
it `DIET` (by analogy with `dairy-free`), so these lines are worth checking separately in evaluation.

This only covers a bare category word. Words that do describe the ingredient keep their usual label, e.g. `dairy-free`
and `non-dairy` are `DIET`, as in TASTEset.

## Section headings

Some ingredient lists are split into parts by a heading line that names a part of the dish rather than an ingredient
(`Dressing`, `For topping`, `For Fruit Filling`, `MEATLOAF`, `FILLING`, `TOPPING`). Leave the whole heading line
unlabeled, including a leading `For`.

| Line | Labels |
|---|---|
| `For topping` | none |
| `FILLING` | none |

Reason: the heading is not an ingredient, it groups the lines below it. As `FOOD` it would be extracted as an extra
ingredient; as `PURPOSE` it would be read as the use of an ingredient on the same line, but there is none. TASTEset is
inconsistent here: `For each sandwich` (recipe 924) and `Ingredientes` (recipe 804) are unlabeled, while `White Sauce`
(recipe 337) and `LEMON BUTTER SAUCE` (recipe 350) are `FOOD`. A model may therefore predict `FOOD` or `PURPOSE` for a
heading; this is counted as a spurious span.

This only covers a line with nothing but the heading. A purpose phrase on an ingredient line keeps its usual label:
in `Mint sprigs, for garnish`, `for garnish` is `PURPOSE`.

This rule was written down on 2026-12-06, after the evaluation, to document how the headings had already been labeled
during annotation; no gold label was changed for it.

## Piece words (slices, leaves, fillets, ...)

A word naming the pieces an ingredient comes in (`slices`, `leaves`, `fillets`, `cloves`, `halves`, `wedges`, `strips`,
`cubes`, `heads`, `bunch`, ...) is a `UNIT`, not part of the `FOOD` span. This holds wherever the word stands: before
the food, after it, and also when the line already has a measuring unit.

| Line | Labels |
|---|---|
| `8 slices bacon, thinly sliced` | `8` QUANTITY, `slices` UNIT, `bacon` FOOD, `thinly sliced` PROCESS |
| `4 cod fillets (1 lb.)` | `4` QUANTITY, `cod` FOOD, `fillets` UNIT, `1` QUANTITY, `lb.` UNIT |
| `48 pecan halves, if desired` | `48` QUANTITY, `pecan` FOOD, `halves` UNIT |
| `1 cup quartered cucumber slices` | `1` QUANTITY, `cup` UNIT, `quartered` PROCESS, `cucumber` FOOD, `slices` UNIT |
| `lemon wedges` | `lemon` FOOD, `wedges` UNIT |

Exceptions:
- The word is part of the ingredient's name: `bay leaf` is one `FOOD` span, and `flat-leaf` / `flat leaf` in
  `flat-leaf parsley` is `PHYSICAL_QUALITY` (a variety, not a piece).
- There is no other food word: in `4 fillets`, `fillets` is the `FOOD`.
- Anatomical cuts are `PART`, not `UNIT`: `chicken` FOOD + `breasts`/`thighs`/`legs` PART.
- A cutting instruction stays `PROCESS`: `cut into 2-inch pieces`, `cut into 2 slices`.

Reason: keeping the piece word out of the `FOOD` span means `cucumber slices`, `cucumber` and `cucumber, sliced` all
link to the same food, and the piece word is kept as information about the amount. TASTEset is inconsistent here: it
uses `UNIT` when the pieces are counted (`8 mint leaves`, `4 halibut fillets`) but usually keeps the word in `FOOD`
after a measuring unit (`2 tablespoons fresh thyme leaves`, `20 ounces pineapple slices`). A model trained on TASTEset
will therefore often predict `cucumber slices` as one `FOOD` span in measured lines.

## Package sizes (small pkg., large can, ...)

A size word directly before a container unit (`pkg.`, `package`, `can`, `box`, `jar`, `bag`, `bottle`, ...) describes
the container, so it goes inside the `UNIT` span. A size word before the food itself stays `PHYSICAL_QUALITY`.

| Line | Labels |
|---|---|
| `1 small pkg. instant pudding (vanilla or lemon)` | `1` QUANTITY, `small pkg.` UNIT, `instant` PHYSICAL_QUALITY, `pudding` FOOD, `vanilla` EXAMPLE, `lemon` EXAMPLE |
| `1 large can Pet milk` | `1` QUANTITY, `large can` UNIT, ... |
| `1 small can crushed pineapple, drained` | `1` QUANTITY, `small can` UNIT, `crushed` PROCESS, `pineapple` FOOD, `drained` PROCESS |
| `2 large eggs, beaten` | `2` QUANTITY, `large` PHYSICAL_QUALITY, `eggs` FOOD, `beaten` PROCESS (size of the food, not a container) |

Reason: as `PHYSICAL_QUALITY` the size would be read as a property of the food ("small pudding") instead of the
package. Keeping it in the `UNIT` span keeps it with what it describes. During unit normalization the size word can be
stripped (`small pkg.` is read as one package), so the unit vocabulary does not grow; the size stays recorded in the
span. TASTEset has one such line, `1 can crushed pineapple (large can)`, labeled `can large` as one `UNIT`. With a
single precedent, a model will usually predict the size as `PHYSICAL_QUALITY` and the container as `UNIT`, which
counts as a boundary error on these lines.

## Store ads and promotions

Some lines contain a store's price promotion pasted after the ingredient. Leave the whole ad unlabeled: the store name,
the price, the validity date, and any amount or unit inside the ad. Only the recipe's own part of the line is labeled.

| Line | Labels |
|---|---|
| `4 cod fillets (1 lb.) King Sooper's 1 lb For $7.99 thru 02/09` | `4` QUANTITY, `cod` FOOD, `fillets` UNIT, `1` QUANTITY, `lb.` UNIT (the ad, `King Sooper's 1 lb For $7.99 thru 02/09`, unlabeled) |
| `1 mango, peeled, chopped Whole Foods 2 ea For $4.00 thru 02/09` | `1` QUANTITY, `mango` FOOD, `peeled` PROCESS, `chopped` PROCESS (the ad, `Whole Foods 2 ea For $4.00 thru 02/09`, unlabeled) |

Reason: the ad describes what the store sells, not what the recipe needs. A `QUANTITY` + `UNIT` from the ad (`1 lb`,
`2 ea`) would be extracted as an extra amount for the ingredient, and a store name is not a `TRADE_NAME`, since it
names a seller, not a product brand. TASTEset follows the same convention in its one such line:
`1 avocado (finely chopped Whole Foods — 5 ea For $5.00 thru 02/09)` (only `1`, `avocado` and `finely chopped` are
labeled). Because TASTEset has only this one example, a model will likely label the numbers, units and store names in
ads, so these lines are worth checking separately in evaluation.

## Non-food items (foil, bags, skewers, twine, ...)

Leave a line listing equipment or packaging rather than something eaten completely unlabeled, including its amount.

| Line | Labels |
|---|---|
| `1 piece aluminum foil, heavy duty` | none |
| `1 gallon ziploc bag` | none |
| `butchers kitchen twine` | none |

Edible cooking aids stay `FOOD`: `Cooking spray` and `vegetable cooking spray` are `FOOD`, as in TASTEset
(`cooking spray`, `Pam` TRADE_NAME + `cooking spray` FOOD).

Reason: these lines are not ingredients, and as `FOOD` they would be extracted into the ingredient list. An unlabeled
line is out of scope, as in the TASTEset corrections. TASTEset is inconsistent here: `8 wooden skewers` and
`3 white paper towels` are unlabeled, but `aluminum foil`, `12 toothpicks`, `bamboo skewer` and `cocktail shaker` are
`FOOD`. A model trained on it will sometimes predict `FOOD` for these items. That counts as a false positive, and it
is a real error for the extraction task, so it is kept in the scores. These lines are also reported separately in
evaluation, so the effect of TASTEset's inconsistency is visible.

## Brand names

Label the brand, including its product line, as `TRADE_NAME`, and the generic food word after it as `FOOD`. Words in
between that describe the food keep their usual label. If the brand name is the only name of the food and no generic
food word follows, the whole name is `TRADE_NAME`.

| Line | Labels |
|---|---|
| `1 large can Pet milk` | `1` QUANTITY, `large can` UNIT, `Pet` TRADE_NAME, `milk` FOOD |
| `1/4 cup KRAFT Light Mayo Reduced Fat Mayonnaise` | `1/4` QUANTITY, `cup` UNIT, `KRAFT Light Mayo` TRADE_NAME, `Reduced Fat` DIET, `Mayonnaise` FOOD |
| `1 env. SHAKE 'N BAKE Chicken Coating Mix` | `1` QUANTITY, `env.` UNIT, `SHAKE 'N BAKE` TRADE_NAME, `Chicken Coating Mix` FOOD |
| `1/4 cup PLANTERS COCKTAIL Peanuts, chopped` | `1/4` QUANTITY, `cup` UNIT, `PLANTERS COCKTAIL` TRADE_NAME, `Peanuts` FOOD, `chopped` PROCESS |
| `3/4 c. Miracle Whip` | `3/4` QUANTITY, `c.` UNIT, `Miracle Whip` TRADE_NAME |

A store name is not a `TRADE_NAME` (see "Store ads and promotions").

Reason: with the brand split off, the `FOOD` span can be linked to a generic food. The generic word does not always say
which food it is, though: `Pet milk` is evaporated milk, not regular milk, and `Miracle Whip` is a salad dressing, not
mayonnaise. Normalization therefore uses a brand-to-product mapping in the reference data before falling back to the
`FOOD` span alone. TASTEset mostly splits the same way (`Knudsen Light` TRADE_NAME + `Sour Cream` FOOD,
`McCormick®` + `Pure Vanilla Extract`, `Pam` + `cooking spray`), but sometimes labels the whole product name as
`TRADE_NAME` (`TACO BELL® Thick & Chunky Salsa`, `McCormick® Tangy Spice Blend`), so a model will not always split it.

## Taste words

A word describing how a food tastes (`sweet`, `semi-sweet`, `bittersweet`, `tart`, `sour`, `salted`, `unsalted`,
`spicy`, `hot`, `mild`, `seasoned`, ...) is a separate `TASTE` span, also when it is part of the food's usual name.

| Line | Labels |
|---|---|
| `2 cups mashed sweet potatoes` | `mashed` PROCESS, `sweet` TASTE, `potatoes` FOOD |
| `1/2 cup dried tart cherries` | `dried` PHYSICAL_QUALITY, `tart` TASTE, `cherries` FOOD |
| `1/2 cup frozen sweet corn thawed` | `frozen` PHYSICAL_QUALITY, `sweet` TASTE, `corn` FOOD, `thawed` PROCESS |
| `1/4 cup unsalted pistachios, chopped` | `unsalted` TASTE, `pistachios` FOOD, `chopped` PROCESS |
| `3 teaspoons sweet Hungarian paprika` | `sweet` TASTE, `Hungarian paprika` FOOD |
| `1/2 cup semi-sweet chocolate chips` | `semi-sweet` TASTE, `chocolate chips` FOOD |
| `1/4 cup seasoned dry bread crumb` | `seasoned` TASTE, `dry` PHYSICAL_QUALITY, `bread crumb` FOOD |

Exceptions:
- The word is not about taste: in `1 c. hot water`, `hot` is a temperature and is `PHYSICAL_QUALITY`; in
  `turkey hot dogs` it is part of the food's name and stays in `FOOD`.
- The rest of the name means nothing on its own without the taste word: `sour cream` and `hot sauce` (also
  `hot pepper sauce`, `Mexican hot sauce`) are one `FOOD` span, like `cheddar cheese` or `all-purpose flour`.
  `sauce` or `cream` alone would not identify the food. TASTEset never splits `sour cream`.

Reason: this follows TASTEset, which splits these words off (`sweet` TASTE + `potatoes` FOOD), so the model is not
penalised for a distinction the training data does not make. The cost is at normalization: for some foods the taste
word decides which food it is (sweet potatoes are a different plant from potatoes, tart cherries a different cherry
from sweet cherries). Normalization therefore reads the `TASTE` span together with the `FOOD` span, the same way it
reads `dry` in `dry` + `Ranch dressing`.

## State when bought vs. preparation steps

A word describing the state the ingredient is bought or stored in is `PHYSICAL_QUALITY`: `dried`, `frozen`,
`refrigerated`, `powdered`, `unbaked`, `uncooked`. A step the cook does is `PROCESS`: `cooked`, `softened`, `thawed`,
`defrosted`, `chopped`, `drained`, `packed`.

| Line | Labels |
|---|---|
| `1/2 teaspoon dried oregano` | `dried` PHYSICAL_QUALITY, `oregano` FOOD |
| `8 ounces refrigerated crescent dinner rolls` | `refrigerated` PHYSICAL_QUALITY, `crescent dinner rolls` FOOD |
| `3/4 cup powdered sugar` | `powdered` PHYSICAL_QUALITY, `sugar` FOOD |
| `1/3 cup thawed and drained frozen chopped spinach` | `thawed` PROCESS, `drained` PROCESS, `frozen` PHYSICAL_QUALITY, `chopped` PROCESS, `spinach` FOOD |
| `1 cup packed brown sugar` | `packed` PROCESS, `brown` COLOR, `sugar` FOOD |

Reason: the state when bought tells which product to buy (dried vs. fresh oregano), while a step tells what to do with
it. TASTEset mostly agrees: `dried` is PHYSICAL_QUALITY 51×, `powdered` 24×, `refrigerated` 10×, `frozen` 63×, while
`softened` is PROCESS 48× and `cooked` 39×. One difference: TASTEset labels `packed` (as in `packed brown sugar`)
PHYSICAL_QUALITY 10×, but packing is how the cook measures it, so here it is `PROCESS`.

## "each" after a count

Leave `each` unlabeled when it follows the count of an ingredient. It only says the number counts items, so the line is
labeled as if it were not there.

| Line | Labels |
|---|---|
| `2 each chicken, whole quartered` | `2` QUANTITY, `chicken` FOOD, `whole` PHYSICAL_QUALITY, `quartered` PROCESS |
| `12 each maraschino cherries` | `12` QUANTITY, `maraschino cherries` FOOD |

The same applies to "each" in a size or nutrition note (`(6 - 8 oz. each)`, `each tbsp 20 calories`), and `ea` inside a
store ad is unlabeled with the rest of the ad.

Reason: a count without a unit already means "this many items", so a `UNIT` label adds nothing and would add `each`
to the unit vocabulary. TASTEset never labels "each". It only appears in size notes, where it is always left out of
every span. The food-service style "2 each" does not appear in TASTEset, so a model may occasionally tag it as `UNIT`.
