"""Build docs/books/all/index.html: one page with a section for every Squish book.

Names, ages, covers and Amazon links are read from docs/books/index.html (the book cards),
so this page cannot drift from the home page. The longer copy for each book lives in COPY below.
Run from the repo root:  python3 docs/books/tools/all_books_build.py
Then run:                python3 docs/books/tools/sitemap_build.py
"""
import html
import json
import re
from pathlib import Path

BOOKS_DIR = Path(__file__).resolve().parents[1]
SITE = "https://squish.run/books"

# Page order. Each group: (heading, [(home page card id, anchor on this page), ...]).
GROUPS = [
    ("First concepts", [("shapes", "shapes"), ("opposites", "opposites"), ("abcs", "abcs"),
                        ("counting", "counting"), ("colors", "colors"),
                        ("shapeshifter-collection", "shapeshifter-collection")]),
    ("Every day with Squish", [("habits", "good-habits"), ("bath", "bath"), ("cleanup", "clean-up"),
                               ("weather", "weather"), ("collection", "collection")]),
    ("Holidays", [("halloween", "trick-or-treat"), ("thanksgiving", "give-thanks"),
                  ("christmas", "12-days-of-christmas"), ("holiday-collection", "holiday-collection")]),
    ("Coloring and crafts", [("coloring", "coloring-book"), ("activity", "activity-book"),
                             ("craft", "craft-book"), ("craft-2", "craft-book-2"), ("origami", "origami-book")]),
]

INSIDE = "Inside this book"
COLLECTION = "Inside this collection"
LOVE = "Toddlers will love to"

# id: (hook, story, list label, [list items], closing line). Plain text; quotes are curled at build time.
COPY = {
    "shapes": (
        "Hexagon? Octagon? Shapes are hard to picture from a word alone. Squish turns into each one, so your child can see it.",
        "With one big POP!, Squish becomes twelve shapes, from a circle and a triangle to a heart, a hexagon and an octagon. Each shape sits next to something your child already knows, like a wheel, a slice of pizza or a stop sign. Before every page turn, Lilyan asks \"What shape will Squish be next?\", so your child gets to guess before the reveal.",
        INSIDE,
        ["Twelve shapes, each matched to an everyday object",
         "Guess-before-you-turn pages that build anticipation",
         "Three \"What Shape Is That?\" recap pages to point and name",
         "A Note for Grown-Ups with simple tips for reading together"],
        "For toddlers and preschoolers ages 2 to 5, at story time or before a shape hunt around the house."),
    "opposites": (
        "Big and small, hot and cold: opposites are hard to explain with words. Squish turns into both sides, so your toddler can see the difference.",
        "Hot is hard to explain, so Squish turns into a flame. Then he turns into ice for cold. He acts out both sides of every pair, and Lilyan asks \"What opposite will Squish be next?\"",
        INSIDE,
        ["12 pairs of opposites, from big and small to awake and asleep",
         "Guess-before-you-turn pages that build anticipation",
         "Three \"Let's Remember Our Opposites\" recap pages",
         "Bright pictures starring Squish and Lilyan"],
        "Good for story time and for the \"which one is bigger?\" stage. For ages 1 to 4."),
    "abcs": (
        "Singing the ABCs is easy. Knowing which letter is which is the hard part. Squish becomes every letter from A to Z.",
        "Each page shows one big, friendly letter, an everyday object that starts with it, and the word in clear capitals, so your child can match the letter, the picture and the word. Squish becomes a giant A beside an apple, a B beside a ball, and so on all the way to Z beside a zebra.",
        INSIDE,
        ["All 26 letters, each with a picture and a word",
         "A next-letter helper on every page for guessing",
         "\"What Letter Is That?\" review pages to point and name",
         "A Note for Grown-Ups with seven simple tips for reading together"],
        "No drilling, no pressure, just a happy purple friend and a lot of pointing and shouting. For ages 1 to 4."),
    "counting": (
        "Counting practice can feel like a quiz. With Squish it feels like snack time: count from one to twenty, one juicy fruit at a time.",
        "Lilyan and Squish count their way from a single red apple to a watermelon cut into twenty slices. Every page has a number, a short rhyme and fruit to point at, so your toddler counts along instead of being tested. Lilyan cannot get enough of the grapes, and the sour limes make Squish scrunch up his face.",
        INSIDE,
        ["Numbers one to twenty, with twenty different fruits",
         "Bouncy rhyming text that is fun to read aloud",
         "\"Let's Count Again!\" recap pages every five numbers",
         "Bright pictures starring Squish and Lilyan"],
        "Read it at snack time, at bedtime or anywhere you can count something together. For ages 1 to 4."),
    "colors": (
        "Red and blue are easy. Teal takes a little help. Squish turns 24 colors into rhymes your toddler will ask to hear again.",
        "Lilyan and her squishy purple best friend, Squish, find colors all around them, from a red ladybug to a swirling teal ocean wave. Each page pairs one color with a short rhyme and a picture to point at, so naming colors becomes a game you play together.",
        INSIDE,
        ["24 colors, from the basics to teal and more",
         "A short, memorable rhyme on every page",
         "Bright pictures starring Squish and Lilyan"],
        "Good for story time, a quiet afternoon or the months before preschool. For ages 1 to 4."),
    "shapeshifter-collection": (
        "Shapes, opposites and the ABCs: three big early-learning jobs in one book, with one shapeshifting friend.",
        "The Shapeshifter Collection brings together the three books where Squish changes shape. He POPs into twelve shapes, from a circle to an octagon; into pairs of opposites, from BIG and SMALL to AWAKE and ASLEEP; and into every letter from A to Z. Each book keeps its own guessing pages and recap pages, so your child can start anywhere.",
        COLLECTION,
        ["Learning Shapes with Squish: twelve shapes beside everyday objects",
         "Learning Opposites with Squish: pairs of opposites on facing pages",
         "Learning ABCs with Squish: A to Z, each letter with a picture and a word",
         "Meet Squish and Meet Lilyan pages, plus a Note for Grown-Ups"],
        "One book that grows with your child. For ages 1 to 4."),
    "habits": (
        "\"Why do I have to brush my teeth?\" Toddlers ask why about every routine. Squish has an answer they will like.",
        "Lilyan asks \"Why do we...?\" about every part of her day, and her squishy purple best friend, Squish, gives a gentle, silly reason a toddler understands. Routines become a game you play together, from the first sleepy yawn to the last brush before bed.",
        INSIDE,
        ["Getting dressed, breakfast, clean hands, sharing, the potty, bath time, brushing teeth and sleep",
         "A repeating \"Why do we...?\" pattern little ones learn to say along",
         "Lilyan says \"All by myself!\" and Squish cheers her on",
         "Simple read-aloud text and bright, friendly pictures"],
        "A good pick when a new routine starts, at bedtime, or any time \"why?\" comes up. For ages 1 to 4."),
    "bath": (
        "\"I don't want a bath!\" A funny sing-along story for toddlers who don't want to take one.",
        "Lilyan has marker spots on her hands, and it's time to wash. Then her best friend Squish lands on the bubble bottle. SQUIRT, oops! Now there are bubbles, and Lilyan can't wait to get in. POP! Squish turns into an arrow, a rubber duck and even a bucket. Mom, Lilyan and Squish scrub along to the tune of \"Head, Shoulders, Knees and Toes.\" But will Lilyan ever want to get OUT?",
        LOVE,
        ["Sing the bath song and point to each part",
         "Shout POP! every time Squish changes",
         "Laugh at Squish with a towel on his head"],
        "Made for the little ones who say no to the bath, no to washing their hair, and no to getting out. It includes a Note for Grown-Ups with simple tips for reading and bath time. For ages 1 to 4."),
    "cleanup": (
        "\"No, I don't want to clean up!\" So Squish turns clean-up into a game.",
        "When Mom says it's time to clean up before bed, Lilyan runs off to play. Her best friend Squish has a better idea. POP! Squish turns into a little wagon. Lilyan fills the wagon with blocks, balls, books and dolls while they sing a cleanup song to the tune of \"Pop Goes the Weasel.\" Then Squish finds one last toy under the bed.",
        LOVE,
        ["Sing the cleanup song and shout POP! together",
         "Answer the big question: why should we clean up?",
         "Play put-the-toys-in-the-wagon with their own toys"],
        "It includes a Note for Grown-Ups with simple ways to read and play together. For ages 1 to 4."),
    "weather": (
        "\"Why do I need a coat?\" Weather is full of whys. Squish answers them, from sunny days to thunderstorms to ice.",
        "Join Squish and Lilyan for one big day of weather. On every page Lilyan asks a question and Squish answers: why we wear sunscreen when it is cloudy, why we go inside when thunder roars, and how to walk on ice like a penguin.",
        INSIDE,
        ["Twelve kinds of weather: sunny, cloudy, windy, rainy, stormy, hail, rainbow, hot, foggy, icy, snowy and cold",
         "Simple safety rules a toddler can say back, like \"When thunder roars, go indoors\"",
         "What to wear for every kind of day, with a \"Check!\" game for getting dressed",
         "Sounds and actions to act out together",
         "A Note for Grown-Ups with simple tips for reading together"],
        "Read it at breakfast, then look out the window together. For ages 1 to 4."),
    "collection": (
        "Routines, counting and colors: three big toddler milestones in one book, all with the same friendly guide.",
        "The Learning with Squish Collection brings together the first three Squish stories. Your toddler follows Lilyan and her squishy purple best friend, Squish, through a day of good habits, counts fruit from one to twenty, and finds 24 colors in rhyme.",
        COLLECTION,
        ["Learning Good Habits with Squish: Lilyan asks \"Why do we...?\" from morning to bedtime",
         "Learning to Count with Squish: count fruit from one to twenty",
         "Learning Colors with Squish: 24 colors, each with a playful rhyme"],
        "One book for many nights of reading, and a thoughtful gift for a growing shelf. For ages 1 to 4."),
    "halloween": (
        "A first trick-or-treat can feel big and a little scary. Squish walks your toddler through it, door by door, counting candy from one to ten.",
        "\"What is trick-or-treating?\" asks Lilyan. Squish explains: we dress up, knock on doors, say \"Trick or treat!\" and get candy. POP! Squish turns into a purple pumpkin, Lilyan dresses as a witch, and George the dog comes along. At every door a friendly costumed kid says hello and drops one more piece of candy into Lilyan's bucket.",
        INSIDE,
        ["Ten friendly costumes, from a ghost and a witch to a mummy and a friendly monster",
         "Count the candy from one to ten, then count the orange pumpkins on a busy street",
         "Practice the big night: knock, say \"Trick or treat!\" and remember \"Thank you!\"",
         "Every costume has a kid inside, so the night feels fun, not frightening",
         "Two \"Who did we meet?\" recap pages and A Note for Grown-Ups"],
        "By the end, Lilyan says, \"Now I know how to trick-or-treat!\" A gentle read-aloud for ages 1 to 4."),
    "thanksgiving": (
        "How do you explain Thanksgiving, and saying thank you, to a toddler? Lilyan asks, and she and Squish spend the whole day finding out.",
        "\"Wake up, Lilyan! Today is Thanksgiving!\" Squish bounces on the bed. The day is full of surprises: a giant Squish balloon in the parade, a POOF of flour that makes Squish look like a ghost, a big pile of leaves to jump in, and a football game where Squish turns into the ball! When the family sits down to dinner, everyone says what they are thankful for. What will Lilyan say?",
        INSIDE,
        ["A cozy family Thanksgiving at home, from wake-up to bedtime",
         "A gentle first lesson in gratitude: why we say thank you, in words a toddler understands",
         "Fun sounds to say together, like \"Gobble, gobble!\", \"Crunch!\" and \"SNAP!\"",
         "A recap page of what everyone was thankful for",
         "A Note for Grown-Ups with simple tips for reading together"],
        "It ends with a question for your child: What are YOU thankful for? For ages 1 to 4."),
    "christmas": (
        "\"How many more days until Christmas?\" Waiting is hard for little ones. Squish and Lilyan sing the countdown, from one star to twelve bells.",
        "\"Twelve!\" says Squish, so he and Lilyan sing The Twelve Days of Christmas to count the days down. Every day Squish gives Lilyan a new present: a star on top of the tree, jingle bells, snowmen, candy canes, twinkle lights and more. But on Christmas morning, Squish's present for Lilyan is empty. What will Squish give her now?",
        INSIDE,
        ["A toddler-friendly version of the classic song, with twelve gifts a child can see and name",
         "Each day's gifts drawn in the right number, from one star to twelve bells",
         "Recap pages that sing back the earlier gifts, plus a \"Can you count them all?\" spread",
         "A duet: your child sings Lilyan's part, you sing the presents",
         "A Note for Grown-Ups with simple tips for reading together"],
        "A cozy read-aloud for the weeks before Christmas, for ages 1 to 4."),
    "holiday-collection": (
        "Three holidays, three stories, one cozy book.",
        "Celebrate fall and winter with Lilyan and her squishy purple best friend, Squish, so you have a story ready for each holiday.",
        COLLECTION,
        ["Learning to Trick-or-Treat with Squish: Squish turns into a purple pumpkin, and Lilyan counts her candy from one to ten",
         "Learning to Give Thanks with Squish: a parade, a pumpkin pie and a family dinner where everyone says what they are thankful for",
         "Learning the 12 Days of Christmas with Squish: sing and count from one star on the tree to twelve bells a-ringing",
         "A Note for Grown-Ups with simple tips for reading together"],
        "A gift for your little one, from the first fall leaves to Christmas morning. For ages 1 to 4."),
    "coloring": (
        "Tiny details are hard for little hands to color. These 50 pages have big, bold shapes made for toddlers.",
        "Lilyan colored Squish, and now it is your child's turn. Every page stars Squish and Lilyan from the Learning with Squish books, with thick outlines and simple scenes a toddler can fill in with crayons or markers. Each picture is printed on one side of the page, so markers will not bleed through to the next one.",
        INSIDE,
        ["50 coloring pages, each printed on its own sheet",
         "Squish waving, first words like OPEN, numbers, and everyday scenes like brushing teeth and tidying toys",
         "A \"This Book Belongs To\" page and a \"Great Job!\" certificate",
         "Big 8.5 x 11 inch pages"],
        "For quiet time, waiting rooms and rainy afternoons. For ages 1 to 4."),
    "activity": (
        "Rainy afternoon, long car ride, little hands that need something to do? Fifty Squish puzzles start easy and grow with your child.",
        "Your child helps Squish find Lilyan in a maze, traces a path to a ball, connects the dots to make a star and hunts for hidden ducks. The activities start easy and get a little harder as the book goes on.",
        INSIDE,
        ["50 activities, each on its own page with a blank back",
         "Mazes, tracing paths, connect-the-dots, seek-and-find, counting, matching and spot the difference",
         "Snip-along cutting pages to do with a grown-up",
         "A \"This Book Belongs To\" page and a \"Great Job!\" certificate",
         "Big 8.5 x 11 inch pages with bold, simple outlines"],
        "For quiet time, car rides and rainy afternoons. Made for ages 2 to 5."),
    "craft": (
        "Build it with scissors, glue and a grown-up. Each of the 40 crafts has its own page.",
        "Snip a mane for a lion, build Squish's house from cut-out shapes, fold a Squish cube, and make finger puppets, a crown, a pinwheel and a door hanger. Each activity is printed on one side of the page, so cutting one out never spoils the next, and the projects get a little harder as the book goes on.",
        INSIDE,
        ["40 cut-and-make projects, from first snips to folding and building",
         "Snipping practice with straight, wiggly and zigzag lines",
         "Make-and-play crafts: bracelets, bookmarks, memory cards, a puzzle, a party hat, a mask and a paper snowflake",
         "Big 8.5 x 11 inch pages, each printed on one side",
         "A \"This Book Belongs To\" page, a medal to cut out and a \"Great Job!\" certificate"],
        "All you need are crayons, children's safety scissors and a little glue or tape. A grown-up helps with every cut. For ages 2 to 5."),
    "craft-2": (
        "Another 40 crafts, now with some easy origami.",
        "Make a Squish sun, a folded puppy and a paper lantern, with a grown-up to help.",
        INSIDE,
        ["40 cut, paste, fold and origami activities",
         "Big 8.5 x 11 inch pages"],
        "You need children's safety scissors and some glue and tape. A grown-up helps with every cut. For ages 2 to 5."),
    "origami": (
        "Fold origami with Squish! 32 paper models, from a cat face to a crane.",
        "Lilyan loves origami, and Squish loves turning into it. Fold a cat face, a paper airplane, a jumping frog and a ninja star, all the way up to the classic crane.",
        INSIDE,
        ["32 paper models in four levels that grow with your child",
         "A printed square for every model, with the faces and colors already on it, so there is nothing to draw",
         "Big step pictures with simple words",
         "Squish POPs into every model, so kids can match their fold to his",
         "A free fold-along video for every model at squish.run/origami",
         "A Note for Grown-Ups with tips for folding together"],
        "Cutting is a grown-up job. The folding is all theirs. For ages 4 to 8."),
}


def curl(text):
    """Escape for HTML and turn straight quotes into curly ones."""
    text = html.escape(text, quote=False)
    text = re.sub(r'(^|[\s(])"', "\\1\u201c", text)
    text = text.replace('"', "\u201d")
    text = re.sub(r"(\w)'(\w)", "\\1\u2019\\2", text)
    return text.replace("'", "\u2019")


def read_home():
    """Pull each book card's name, ages and Amazon links from the home page."""
    page = (BOOKS_DIR / "index.html").read_text(encoding="utf-8")
    found = {}
    for part in re.split(r'(?=<article class="card card--book" id="book-)', page)[1:]:
        part = part[:part.find("</article>")]
        bid = re.search(r'id="book-([a-z0-9-]+)"', part).group(1)
        name = html.unescape(re.search(r'class="card-name">(.*?)</span>', part, re.S).group(1)).strip()
        buy = re.search(r'class="card-buy" href="([^"]+)"', part).group(1)
        formats = []
        for url, label in re.findall(r'<a href="([^"]+)"[^>]*class="format-chip">(.*?)</a>', part, re.S):
            label = re.sub(r"<svg.*?</svg>", "", label, flags=re.S).strip()
            formats.append((label.split()[0], url))  # "Ebook $2.99" becomes "Ebook": no prices on this page
        found[bid] = {"name": name, "buy": buy, "formats": formats}
    wall = page[page.find('id="cover-wall"'):]
    wall = wall[:wall.find("</section>")]
    rows = [(d, re.findall(r'href="#book-([a-z0-9-]+)"', r))
            for d, r in re.findall(r'data-rail="(right|left)"(.*?)</div></div></div>', wall, re.S)]
    return found, rows


def cover_wall(home, rows, anchors):
    """The home page's two sliding rows of covers. Here each cover jumps to its book on this page."""
    out = ['  <div class="cover-wall" id="cover-wall" role="group" aria-label="All the Learning with Squish books">',
           '    <div class="cover-tilt">']
    for n, (direction, ids) in enumerate(rows, 1):
        out.append(f'      <div class="cover-row rail" data-rail="{direction}" role="group" aria-label="Book covers, row {n}"><div class="rail-track"><div class="rail-set cover-set">')
        for bid in ids:
            name = html.escape(home[bid]["name"])
            out.append(f'        <a href="#{anchors[bid]}"><img src="../assets/covers/wall/{bid}.webp" alt="{name}" width="400" height="400" decoding="async"></a>')
        out.append('      </div></div></div>')
    out += ['    </div>', '  </div>', '  <div class="rail-ctl" data-ctl="pause"></div>']
    return "\n".join(out)


def section(bid, anchor, book, first):
    hook, story, label, items, closing = COPY[bid]
    name = html.escape(book["name"])
    order = {"Paperback": 0, "Ebook": 1, "Hardback": 2}
    formats = sorted(book["formats"], key=lambda f: order.get(f[0], 9))
    load = 'fetchpriority="high"' if first else 'loading="lazy" decoding="async"'
    out = [f'    <article class="book" id="{anchor}">',
           '      <div class="cover"><picture>',
           f'        <source srcset="../assets/covers/{bid}.webp" type="image/webp">',
           f'        <img src="../assets/covers/{bid}.jpg" alt="Cover of {name}" width="900" height="900" {load}>',
           '      </picture></div>',
           '      <div class="words">',
           f'        <h3>{name}</h3>',
           f'        <p class="hook">{curl(hook)}</p>',
           f'        <p>{curl(story)}</p>',
           f'        <p class="label">{label}:</p>',
           '        <ul>']
    out += [f'          <li>{curl(i)}</li>' for i in items]
    out += ['        </ul>',
            f'        <p class="when">{curl(closing)}</p>',
            '        <div class="acts">']
    for kind, url in formats:
        k = kind.lower()
        out.append(f'          <a class="buy buy--{k}" href="{url}" target="_blank" rel="noopener" aria-label="Buy the {k} of {name} on Amazon">Buy the {k} on Amazon</a>')
    out += ['        </div>', '      </div>', '    </article>']
    return "\n".join(out)


def build():
    home, wall_rows = read_home()
    anchors = {b: a for _, group in GROUPS for b, a in group}
    on_wall = sorted(b for _, ids in wall_rows for b in ids)
    assert on_wall == sorted(anchors), "the home page cover rows and this page disagree"
    wanted = [bid for _, rows in GROUPS for bid, _ in rows]
    missing = sorted(set(home) - set(wanted))
    extra = sorted(set(wanted) - set(home))
    assert not missing and not extra, f"home page and this page disagree: missing {missing}, extra {extra}"
    assert sorted(COPY) == sorted(wanted), "COPY and GROUPS disagree"

    menu, body, ld, first = [], [], [], True
    for gi, (heading, rows) in enumerate(GROUPS):
        links = " ".join(f'<a href="#{a}">{html.escape(MENU_NAMES[b])}</a>' for b, a in rows)
        menu.append(f'      <div class="jump-row"><span class="jump-name">{heading}</span>{links}</div>')
        body.append(f'  <section class="group" aria-labelledby="g{gi}">\n    <h2 id="g{gi}">{heading}</h2>')
        for b, a in rows:
            body.append(section(b, a, home[b], first))
            first = False
            ld.append({"@type": "ListItem", "position": len(ld) + 1, "name": home[b]["name"], "url": f"{SITE}/all/#{a}"})
        body.append('    <p class="up"><a href="#book-list">Back to the list of books</a></p>\n  </section>')

    page = TEMPLATE.replace("{{MENU}}", "\n".join(menu)).replace("{{BODY}}", "\n".join(body))
    page = page.replace("{{WALL}}", cover_wall(home, wall_rows, anchors)).replace("{{RAIL_JS}}", RAIL_JS)
    page = page.replace("{{LD}}", json.dumps({"@context": "https://schema.org", "@type": "ItemList",
                                               "name": "Learning with Squish books", "itemListElement": ld},
                                              ensure_ascii=False))
    out = BOOKS_DIR / "all" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(len(wanted), "books written to", out)


MENU_NAMES = {"shapes": "Shapes", "opposites": "Opposites", "abcs": "ABCs", "counting": "Counting", "colors": "Colors",
              "shapeshifter-collection": "Shapeshifter Collection", "habits": "Good Habits", "bath": "Bath",
              "cleanup": "Clean Up", "weather": "Weather", "collection": "The Collection",
              "halloween": "Trick-or-Treat", "thanksgiving": "Give Thanks", "christmas": "12 Days of Christmas",
              "holiday-collection": "Holiday Collection", "coloring": "Coloring Book", "activity": "Activity Book",
              "craft": "Craft Book", "craft-2": "Craft Book 2", "origami": "Origami Book"}


RAIL_JS = r"""  // Sliding cover rows: the same engine as the home page (docs/books/index.html).
  var rails = [], root = document.documentElement;
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    function Rail(el) {
      var track = el.firstElementChild, set = track.firstElementChild, toRight = el.dataset.rail === "right";
      var self = { el: el, why: {} }, anim = null, width = 0, ms = 0, glide = 0, rest = 0;
      set.querySelectorAll("a,img").forEach(function (n) { n.draggable = false; });
      function build() {
        var w = set.offsetWidth;
        if (!w || (w === width && el.dataset.at === String(el.offsetWidth))) return;
        el.dataset.at = el.offsetWidth;
        var need = Math.ceil(el.offsetWidth / w) + 1, part = anim ? (anim.currentTime % ms) / ms : 0;
        while (track.children.length > need) track.lastElementChild.remove();
        while (track.children.length < need) {
          var copy = set.cloneNode(true);
          copy.setAttribute("aria-hidden", "true");
          copy.querySelectorAll("[id]").forEach(function (n) { n.removeAttribute("id"); });
          copy.querySelectorAll("a,button").forEach(function (n) { n.tabIndex = -1; });
          copy.querySelectorAll("img").forEach(function (n) { n.alt = ""; });
          track.appendChild(copy);
        }
        width = w; ms = w / 34 * 1000;   // about 34 pixels a second
        if (anim) anim.cancel();
        var a = "translate3d(0,0,0)", b = "translate3d(" + -w + "px,0,0)";
        anim = track.animate({ transform: toRight ? [b, a] : [a, b] }, { duration: ms, iterations: Infinity });
        anim.currentTime = part * ms;
        sync();
      }
      function sync() { if (!anim) return; if (Object.keys(self.why).length || root.classList.contains("motion-off")) anim.pause(); else anim.play(); }
      function nudge(dx) {              // move the cards dx pixels to the right
        if (!anim) return;
        var t = (anim.currentTime + (toRight ? dx : -dx) / width * ms) % ms;
        anim.currentTime = t < 0 ? t + ms : t;
      }
      function hold(name, on) { if (on) self.why[name] = 1; else delete self.why[name]; sync(); }
      function restFor(t) { hold("rest", true); clearTimeout(rest); rest = setTimeout(function () { hold("rest", false); }, t); }
      function slide(dx) {              // smooth move for the arrow buttons
        cancelAnimationFrame(glide); restFor(5000);
        var start = performance.now(), done = 0;
        (function step(now) {
          var p = Math.min(1, Math.max(0, now - start) / 420), at = dx * (1 - Math.pow(1 - p, 3));
          nudge(at - done); done = at;
          if (p < 1) glide = requestAnimationFrame(step);
        })(start);
      }
      // Swipe or drag. Up and down still scrolls the page.
      var down = null, dragged = false;
      el.addEventListener("pointerdown", function (e) {
        if (e.button) return;
        cancelAnimationFrame(glide); dragged = false;
        down = { id: e.pointerId, x: e.clientX, last: e.clientX, t: e.timeStamp, v: 0 }; hold("touch", true);
      });
      el.addEventListener("pointermove", function (e) {
        if (!down || e.pointerId !== down.id) return;
        if (!dragged) {
          if (Math.abs(e.clientX - down.x) < 7) return;
          dragged = true; down.last = e.clientX; el.setPointerCapture(e.pointerId); el.classList.add("is-drag");
        }
        var dx = e.clientX - down.last, dt = Math.max(1, e.timeStamp - down.t);
        nudge(dx); down.v = down.v * .6 + dx / dt * .4; down.last = e.clientX; down.t = e.timeStamp;
      });
      function up(e) {
        if (!down || e.pointerId !== down.id) return;
        var v = e.timeStamp - down.t > 80 ? 0 : down.v; down = null;
        el.classList.remove("is-drag"); hold("touch", false);
        if (!dragged) return;
        restFor(2500);
        var prev = performance.now();
        glide = requestAnimationFrame(function step(now) {
          var dt = now - prev; prev = now; nudge(v * dt); v *= Math.pow(.996, dt);
          if (Math.abs(v) > .02) glide = requestAnimationFrame(step);
        });
      }
      el.addEventListener("pointerup", up); el.addEventListener("pointercancel", up);
      el.addEventListener("click", function (e) { if (dragged) { e.preventDefault(); e.stopPropagation(); dragged = false; } }, true);
      el.addEventListener("wheel", function (e) { if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) { e.preventDefault(); nudge(-e.deltaX); restFor(1500); } }, { passive: false });
      if (window.matchMedia("(hover: hover)").matches) {
        el.addEventListener("mouseenter", function () { hold("hover", true); });
        el.addEventListener("mouseleave", function () { hold("hover", false); });
      }
      // Keyboard: bring the focused card into view and wait there.
      el.addEventListener("focusin", function (e) {
        el.scrollLeft = 0;
        if (!e.target.matches(":focus-visible")) return;
        hold("focus", true); show(e.target);
      });
      el.addEventListener("focusout", function () { hold("focus", false); });
      el.addEventListener("scroll", function () { el.scrollLeft = 0; });
      function show(node) {
        var r = node.getBoundingClientRect(), mid = (r.left + r.right) / 2;
        if (r.left < 12 || r.right > window.innerWidth - 12) nudge(window.innerWidth / 2 - mid);
      }
      self.build = build; self.sync = sync; self.hold = hold; self.slide = slide; self.show = show;
      el.classList.add("is-live"); build();
      return self;
    }
  if (!reduceMotion && Element.prototype.animate) {
    document.querySelectorAll("[data-rail]").forEach(function (el) { rails.push(Rail(el)); });
    window.addEventListener("resize", function () { rails.forEach(function (r) { r.build(); }); });
    window.addEventListener("load", function () { rails.forEach(function (r) { r.build(); }); });
    var box = document.querySelector("[data-ctl]");
    if (box) {
      var b = document.createElement("button"); b.type = "button"; b.setAttribute("aria-label", "Pause the moving pictures");
      b.innerHTML = '<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path class="i-pause" fill="currentColor" d="M7 5h3.6v14H7zM13.4 5H17v14h-3.6z"/><path class="i-play" fill="currentColor" d="M8 5l11 7-11 7z"/></svg>';
      b.addEventListener("click", function () {
        var off = !root.classList.contains("motion-off");
        root.classList.toggle("motion-off", off);
        rails.forEach(function (r) { r.sync(); });
        b.setAttribute("aria-label", off ? "Play the moving pictures" : "Pause the moving pictures");
      });
      box.appendChild(b);
    }
    if ("IntersectionObserver" in window) {
      var watch = new IntersectionObserver(function (es) {
        es.forEach(function (e) { rails.forEach(function (r) { if (r.el === e.target) r.hold("off", !e.isIntersecting); }); });
      }, { rootMargin: "80px" });
      document.querySelectorAll("[data-rail]").forEach(function (el) { watch.observe(el); });
    }
  }"""

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>All the Squish Books: What Is Inside Each One | Learning with Squish</title>
<meta name="description" content="Every Learning with Squish picture, activity and craft book in one place, with what is inside each one and a link to get it on Amazon." />
<link rel="canonical" href="https://squish.run/books/all/" />
<meta property="og:type" content="website" />
<meta property="og:title" content="All the Squish Books: What Is Inside Each One" />
<meta property="og:description" content="Every Learning with Squish book in one place, with what is inside each one." />
<meta property="og:url" content="https://squish.run/books/all/" />
<meta property="og:image" content="https://squish.run/books/assets/og-image.jpg" />
<meta property="og:image:alt" content="Squish and Lilyan with the Learning with Squish books" />
<meta name="twitter:card" content="summary_large_image" />
<link rel="icon" type="image/png" href="../assets/favicon.png" />
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Baloo+2:wght@600;700;800&family=Nunito:wght@400;600;700;800&display=swap" rel="stylesheet">
<script type="application/ld+json">{{LD}}</script>
<style>
  * { box-sizing: border-box; }
  html { scroll-padding-top: 84px; }
  body { margin: 0; font-family: 'Nunito', sans-serif; color: #3B2352; line-height: 1.55; font-size: 17px;
    background: linear-gradient(135deg, #FFF3D6 0%, #F3E6FF 45%, #E0F0FF 100%); background-attachment: fixed; }
  .skip { position: absolute; left: -999px; top: 0; background: #fff; color: #39205C; padding: 10px 14px; font-weight: 800; z-index: 5; }
  .skip:focus { left: 8px; top: 8px; }
  /* Sticky header, copied from the home page so both pages match. */
  .site-header { position: sticky; top: 0; z-index: 60; padding: 18px 0;
    transition: background .28s ease, box-shadow .28s ease, padding .28s ease; }
  .nav-inner { position: relative; max-width: 1160px; margin: 0 auto; padding: 0 28px;
    display: flex; align-items: center; justify-content: space-between; gap: 20px; }
  .nav-toggle { display: none; background: none; border: none; padding: 8px; margin: -8px; color: #4B2D6F; cursor: pointer; }
  .nav-toggle svg { display: block; width: 26px; height: 26px; }
  .brand { display: flex; align-items: center; gap: 10px; text-decoration: none; color: #4B2D6F;
    font-family: 'Baloo 2', sans-serif; font-weight: 800; font-size: 18px; white-space: nowrap; }
  .brand-logo { width: 36px; height: 36px; object-fit: contain; }
  .site-nav { display: flex; align-items: center; gap: 26px; font-weight: 700; font-size: 15px; }
  .nav-link { text-decoration: none; color: #5B4470; padding: 6px 0; }
  .nav-link[aria-current="page"] { color: #39205C; font-weight: 800; }
  .nav-cta { text-decoration: none; font-family: 'Baloo 2', sans-serif; font-weight: 800; font-size: 15px; color: #3B1F5C;
    background: #FFD34D; padding: 11px 24px; border-radius: 999px; box-shadow: 0 5px 0 #E0AB00;
    transition: transform .18s ease, background-color .18s ease; }
  .nav-cta:hover { transform: translateY(-3px); background-color: #FFC940; }
  .nav-cta.nav-cta--join { background: #fff; color: #5A2794; box-shadow: 0 5px 0 #C9B3EA; border: 2px solid #C9B3EA; }
  .nav-cta.nav-cta--join:hover { background-color: #F3EAFD; }
  .progress-track { position: absolute; left: 0; right: 0; bottom: 0; height: 4px; }
  .progress-bar { height: 100%; width: 0%; background: linear-gradient(90deg,#FFD34D,#FF7DAE,#7B3FBF); }
  @media (min-width: 861px) and (max-width: 1180px) { .nav-link--parents { display: none; } }
  @media (max-width: 860px) {
    .nav-toggle { display: inline-flex; align-items: center; justify-content: center; min-width: 44px; min-height: 44px; }
    .site-nav { position: absolute; top: calc(100% + 14px); left: 0; right: 0; z-index: 50; flex-direction: column; align-items: stretch; gap: 0;
      background: #fff; box-shadow: 0 16px 30px rgba(75,45,111,.2); border-radius: 20px; padding: 0 20px;
      max-height: 0; overflow: hidden; opacity: 0; visibility: hidden;
      transition: max-height .3s ease, padding .3s ease, opacity .2s ease, visibility .3s; }
    .site-nav.is-open { max-height: 420px; padding: 14px 20px 20px; opacity: 1; visibility: visible; }
    .site-nav .nav-link { padding: 12px 0; border-bottom: 1px solid rgba(75,45,111,.1); }
    .site-nav .nav-cta { margin-top: 14px; text-align: center; }
  }
  @media (prefers-reduced-motion: reduce) { .site-header, .site-nav, .nav-cta { transition: none; } }
  main { padding: 0 0 56px; overflow-x: clip; }
  .wrap { max-width: 980px; margin: 0 auto; padding: 0 20px; }
  .hero { text-align: center; padding: 8px 0 18px; }
  h1 { font-family: 'Baloo 2', sans-serif; font-weight: 800; font-size: clamp(32px, 6vw, 46px); line-height: 1.05; color: #39205C; margin: 8px 0 10px; }
  .lead { max-width: 620px; margin: 0 auto; font-weight: 700; color: #5B4470; }
  /* Two sliding rows of covers, copied from the home page. */
  .cover-wall { --w: max(clamp(132px,17vw,220px),12vw); --g: clamp(12px,1.4vw,20px); position: relative; margin-top: 4px; padding: 22px 0 34px; overflow: hidden; }
  .cover-tilt { transform: rotate(-3deg) scale(1.04); }
  .rail { overflow-x: auto; padding: 14px 0 44px; margin-bottom: -14px; }
  .cover-row.rail { padding: 12px 0 44px; margin-bottom: -30px; }
  .rail-track { display: flex; width: max-content; }
  .rail-set { display: flex; flex: none; gap: var(--g, 20px); padding: 0 var(--g, 20px) 0 0; margin: 0; list-style: none; }
  .rail.is-live { overflow: hidden; touch-action: pan-y pinch-zoom; cursor: grab; user-select: none; -webkit-user-select: none; }
  .rail.is-live .rail-track { will-change: transform; }
  .rail.is-drag { cursor: grabbing; }
  .rail img { -webkit-user-drag: none; -webkit-touch-callout: none; }
  .cover-set a { display: block; border-radius: 16px; background: #fff; box-shadow: 0 10px 20px rgba(75,45,111,.24); }
  .cover-set a:focus-visible { outline: 4px solid #4B2D6F; outline-offset: -4px; }
  .cover-set img { display: block; width: var(--w); height: var(--w); object-fit: cover; border-radius: 16px; }
  .rail-ctl { position: relative; z-index: 2; display: flex; justify-content: center; gap: 10px; margin: -6px 0 18px; }
  .rail-ctl button { width: 44px; height: 44px; display: grid; place-items: center; padding: 0; border: 0; border-radius: 50%; background: #4B2D6F; color: #fff; cursor: pointer; }
  .rail-ctl button:hover { background: #39205C; }
  .rail-ctl button:focus-visible { outline: 4px solid #4B2D6F; outline-offset: 3px; }
  .rail-ctl .i-play, .motion-off .rail-ctl .i-pause { display: none; }
  .motion-off .rail-ctl .i-play { display: inline; }
  @media (prefers-reduced-motion: reduce) { .rail-ctl { display: none; } .rail { padding-inline: 14px; } }
  .jump { scroll-margin-top: 84px; background: #fff; border: 3px solid #E6D6FA; border-radius: 22px; padding: 14px 16px; margin: 8px 0 28px; }
  .jump-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 6px 0; }
  .jump-name { font-family: 'Baloo 2', sans-serif; font-weight: 800; color: #39205C; flex: 0 0 100%; }
  .jump a { display: inline-block; background: #F3E9FF; color: #4B2D6F; font-weight: 800; font-size: 15px; text-decoration: none; padding: 10px 14px; border-radius: 999px; }
  .jump a:hover { background: #E6D6FA; }
  h2 { font-family: 'Baloo 2', sans-serif; font-weight: 800; font-size: clamp(26px, 5vw, 34px); color: #39205C; margin: 34px 0 14px; }
  .book { background: #fff; border-radius: 24px; border: 3px solid #E6D6FA; box-shadow: 0 10px 24px rgba(90,39,148,.12);
    padding: 20px; margin: 0 0 20px; display: grid; grid-template-columns: 280px 1fr; gap: 24px; align-items: start; }
  .book:target { border-color: #5A2794; }
  picture { display: contents; }
  .cover img { width: 100%; height: auto; aspect-ratio: 1 / 1; border-radius: 14px; display: block; background: #F3E9FF; }
  h3 { font-family: 'Baloo 2', sans-serif; font-weight: 800; font-size: 26px; line-height: 1.15; color: #39205C; margin: 0 0 8px; }
  .words p { margin: 0 0 12px; max-width: 62ch; }
  .hook { font-weight: 800; color: #39205C; }
  .label { font-weight: 800; color: #39205C; margin-bottom: 4px !important; }
  .words ul { margin: 0 0 12px; padding-left: 22px; max-width: 62ch; }
  .words li { margin: 0 0 5px; }
  .when { font-weight: 700; color: #5B4470; }
  .acts { display: flex; flex-wrap: wrap; align-items: center; gap: 16px 14px; margin-top: 16px; padding-bottom: 6px; }
  .buy { display: inline-block; font-family: 'Baloo 2', sans-serif; font-weight: 800; font-size: 18px; color: #3B1F5C; background: #FFD34D;
    text-decoration: none; padding: 12px 22px; border-radius: 14px; box-shadow: 0 6px 0 #E0AB00; min-height: 44px; }
  .buy:hover { background: #FFDD6E; }
  .buy--ebook { background: #E2D2FB; box-shadow: 0 6px 0 #B99AEA; }
  .buy--ebook:hover { background: #EBDFFD; }
  .buy--hardback { background: #CFE6FF; box-shadow: 0 6px 0 #8DBDEE; }
  .buy--hardback:hover { background: #DDEEFF; }
  .up { text-align: center; margin: 4px 0 0; }
  .up a { font-weight: 800; color: #5A2794; display: inline-block; padding: 10px 0; }
  .cta { text-align: center; background: #fff; border-radius: 24px; padding: 24px 20px; border: 3px solid #E6D6FA; margin-top: 34px; }
  .cta h2 { margin: 0; font-size: 26px; }
  .cta p { margin: 6px 0 0; font-weight: 700; }
  .cta .buy { margin-top: 12px; }
  .small { font-size: 14px; color: #5B4470; text-align: center; margin-top: 22px; }
  .small a { color: #5A2794; font-weight: 800; }
  a:focus-visible { outline: 3px solid #5A2794; outline-offset: 3px; }
  @media (max-width: 720px) {
    .book { grid-template-columns: 1fr; padding: 16px; gap: 14px; }
    .cover { max-width: 260px; margin: 0 auto; width: 100%; }
    h3 { font-size: 23px; }
    .buy { width: 100%; text-align: center; }
  }
</style>
</head>
<body id="top">
<a class="skip" href="#books">Skip to the books</a>
<header class="site-header" id="site-header">
  <div class="nav-inner">
    <a href="../" class="brand">
      <img src="../assets/squish-mascot.png" alt="" class="brand-logo" width="313" height="294">
      <span>Learning with Squish</span>
    </a>
    <button type="button" class="nav-toggle" id="nav-toggle" aria-expanded="false" aria-controls="site-nav" aria-label="Toggle menu">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true">
        <line x1="3" y1="6" x2="21" y2="6"></line>
        <line x1="3" y1="12" x2="21" y2="12"></line>
        <line x1="3" y1="18" x2="21" y2="18"></line>
      </svg>
    </button>
    <nav class="site-nav" id="site-nav" aria-label="Primary">
      <a href="#top" class="nav-link" aria-current="page">Books</a>
      <a href="../#read-alouds" class="nav-link">Videos</a>
      <a href="../#printables" class="nav-link">Free Printables</a>
      <a href="../learn/" class="nav-link nav-link--parents">For Parents</a>
      <a href="../#about" class="nav-link">About</a>
      <a href="../subscribe/?src=all-books-nav" class="nav-cta nav-cta--join">Join the Squish List</a>
      <a href="#book-list" class="nav-cta">Get the books</a>
    </nav>
  </div>
  <div class="progress-track"><div class="progress-bar" id="progress-bar"></div></div>
</header>
<main id="books">
  <div class="wrap">
  <section class="hero">
    <h1>All the Squish books</h1>
    <p class="lead">Every Learning with Squish book, with what is inside each one. Pick a book, then get it on Amazon.</p>
  </section>
  </div>
{{WALL}}
  <div class="wrap">
  <nav class="jump" id="book-list" aria-label="Books on this page">
{{MENU}}
  </nav>
{{BODY}}
  <section class="cta">
    <h2>Want a free Squish story first?</h2>
    <p>Join the Squish List. Free story now, a few gift emails in your first month, then about one email a week. Unsubscribe anytime.</p>
    <a class="buy" href="../subscribe/?src=all-books">Join the Squish List</a>
    <p class="small">For parents and grown-ups (18+).</p>
  </section>
  <p class="small">The buttons open Amazon in a new tab. Konjo Publishing. <a href="../privacy/">Privacy</a></p>
  </div>
</main>
<script>
(function () {
  var navToggle = document.getElementById("nav-toggle");
  var siteNav = document.getElementById("site-nav");
  if (navToggle && siteNav) {
    var closeNav = function () { siteNav.classList.remove("is-open"); navToggle.setAttribute("aria-expanded", "false"); };
    navToggle.addEventListener("click", function () {
      var isOpen = siteNav.classList.toggle("is-open");
      navToggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });
    siteNav.querySelectorAll("a").forEach(function (link) { link.addEventListener("click", closeNav); });
    document.addEventListener("keydown", function (event) { if (event.key === "Escape") closeNav(); });
  }
  var progressBar = document.getElementById("progress-bar");
  var header = document.getElementById("site-header");
  var onScroll = function () {
    var doc = document.documentElement;
    var max = doc.scrollHeight - window.innerHeight;
    var pct = max > 0 ? (window.scrollY / max) * 100 : 0;
    if (progressBar) progressBar.style.width = pct + "%";
    if (header) {
      var on = window.scrollY > 40;
      header.classList.toggle("is-scrolled", on);
      header.style.background = on ? "rgba(255,255,255,.94)" : "transparent";
      header.style.boxShadow = on ? "0 4px 18px rgba(123,63,191,.18)" : "none";
      header.style.padding = on ? "12px 0" : "18px 0";
    }
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

{{RAIL_JS}}
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    build()
