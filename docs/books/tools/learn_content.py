"""Content for the Parents' Corner (squish.run/books/learn/).

Rules: every tip carries at least two independent sources; no em dashes;
complete sentences; nothing asks for a child's name, age or photo.
Lily moments are real events Wes has shared; leave "moment" out when there is none.
"""

BOOKS = {
    "habits": {
        "name": "Learning Good Habits with Squish",
        "asin": "B0HCX5RLW6",
        "cover": "habits",
        "line": "Why do we brush our teeth and wash our hands? Lilyan asks about her whole day, from waking up to bedtime.",
    },
    "cleanup": {
        "name": "Learning to Clean Up with Squish",
        "asin": "B0HXCSVVBJ",
        "cover": "cleanup",
        "line": "Lilyan does not want to clean up, so Squish turns into a little wagon and they sing while they work.",
    },
    "bath": {
        "name": "Learning to Take a Bath with Squish",
        "asin": "B0HXY7VPH6",
        "cover": "bath",
        "line": "\u201cI don't want a bath!\u201d Then Squish lands on the bubble bottle, and bath time turns into a song.",
    },
    "counting": {
        "name": "Learning to Count with Squish",
        "asin": "B0HDN4JZZV",
        "cover": "counting",
        "line": "Count from one red apple to twenty slices of watermelon, stopping every five numbers to count again.",
    },
    "shapes": {
        "name": "Learning Shapes with Squish",
        "asin": "B0HHJW1W4W",
        "cover": "shapes",
        "line": "POP! Squish turns into a circle, a triangle, a heart and more: 12 shapes to name together.",
    },
    "colors": {
        "name": "Learning Colors with Squish",
        "asin": "B0HDYP2P3T",
        "cover": "colors",
        "line": "Twenty-four colors, each with a short rhyme and a picture to point to.",
    },
    "activity": {
        "name": "The Learning with Squish Activity Book",
        "asin": "B0HN3K8938",
        "cover": "activity",
        "line": "Fifty mazes, tracing paths and dot-to-dots that start easy and get a little harder.",
    },
    "coloring": {
        "name": "The Learning with Squish Coloring Book",
        "asin": "B0HN3F1HX6",
        "cover": "coloring",
        "line": "Big, simple pages of Squish and Lilyan, made for chunky crayons and little hands.",
    },
    "weather": {
        "name": "Learning Weather with Squish",
        "asin": "B0HNFKHBY1",
        "cover": "weather",
        "line": "Sun hat or snow boots? Squish and Lilyan learn what to wear in every kind of weather.",
    },
    "halloween": {
        "name": "Learning to Trick-or-Treat with Squish",
        "asin": "B0HNFQP9B6",
        "cover": "halloween",
        "line": "Squish and Lilyan go trick-or-treating and count from one to ten along the way.",
    },
    "thanksgiving": {
        "name": "Learning to Give Thanks with Squish",
        "asin": "B0HRMZ5GBD",
        "cover": "thanksgiving",
        "line": "A parade, a pumpkin pie and a table full of family. By dinner, Lilyan knows why we say thank you.",
    },
    "christmas": {
        "name": "Learning the 12 Days of Christmas with Squish",
        "asin": "B0HPBBKBZ9",
        "cover": "christmas",
        "line": "Count and sing from one to twelve with Squish and Lilyan.",
    },
}

PRINTABLES = {
    "potty": {
        "name": "Squish potty chart",
        "short": "potty chart",
        "path": "potty-chart/",
        "line": "Six weeks of stars to color or sticker, one for each day your toddler tries the potty.",
    },
    "bedtime": {
        "name": "Squish bedtime routine chart",
        "short": "bedtime chart",
        "path": "bedtime-chart/",
        "line": "A picture chart of the bedtime steps, so your toddler can see what comes next.",
    },
    "bedtime-kit": {
        "name": "Squish bedtime starter kit",
        "short": "bedtime kit",
        "path": "bedtime-kit/",
        "line": "A bedtime story and a routine chart in one free kit.",
    },
    "brushing": {
        "name": "Squish toothbrushing chart",
        "short": "brushing chart",
        "path": "brushing-chart/",
        "line": "Morning and night stars for brushing, with Squish cheering along.",
    },
    "morning": {
        "name": "Squish morning checklist",
        "short": "morning checklist",
        "path": "morning-checklist/",
        "line": "A picture checklist for getting up, dressed and out the door.",
    },
}

PILLARS = {
    "potty": {
        "name": "Potty training",
        "printable": "potty",
        "book": "habits",
        "desc": "Readiness, starting out, accidents, refusals and scary public toilets.",
        "intro": "Potty training is a big step for a toddler and a lot of laundry for a grown-up. These pages cover the parts that trip families up most, from knowing when to start to the potty stall at bedtime.",
    },
    "bedtime": {
        "name": "Bedtime and sleep",
        "printable": "bedtime",
        "book": "habits",
        "desc": "How much sleep toddlers need, a bedtime routine that sticks, and ending \u201cone more story.\u201d",
        "intro": "Bedtime is where a lot of our Squish reading happens. Here is what helps a toddler wind down and stay down.",
    },
    "routines": {
        "name": "Daily routines",
        "printable": "morning",
        "book": "habits",
        "desc": "Why routines help, smoother mornings, cleanup time, and the two-choices trick for getting dressed.",
        "intro": "Toddlers do best when they know what comes next. These pages help you build simple routines and get through the daily battles with less fuss.",
    },
    "feelings": {
        "name": "Big feelings",
        "printable": None,
        "book": None,
        "desc": "Tantrums, sharing, naming feelings, waiting for a turn, and what toddlers can't do yet.",
        "intro": "These pages help you stay calm, name what your toddler feels and hold the limit kindly.",
    },
    "reading": {
        "name": "Reading together",
        "printable": None,
        "book": "colors",
        "desc": "Reading aloud so toddlers talk back, read it again, and funny voices.",
        "intro": "Reading together is one of the best things you can do with a toddler, and it does not need to be quiet or still. Here is how to get the most out of story time.",
    },
    "health": {
        "name": "Healthy habits",
        "printable": "brushing",
        "book": "habits",
        "desc": "Teeth, handwashing, sneezes, screens and other everyday health habits.",
        "intro": "Brushing, sneezing into an elbow and screen time: the small daily habits that add up. Every health page ends with a reminder to ask your pediatrician.",
    },
    "play": {
        "name": "Play and learning",
        "printable": None,
        "book": "activity",
        "desc": "Scribbles, tracing, shapes, everyday math and active play.",
        "intro": "Toddlers learn by playing. These pages show simple ways to build early writing, math and movement into the day.",
    },
    "holidays": {
        "name": "Holidays and seasons",
        "printable": None,
        "book": None,
        "desc": "Safe and calm holidays with little ones, from egg hunts to trick-or-treat.",
        "intro": "Holidays are exciting and a little wild with a toddler. These pages keep them safe, calm and fun.",
    },
}

ARTICLES = []


def add(**kw):
    ARTICLES.append(kw)


# ---------- Potty training ----------

add(
    pillar="potty",
    slug="ready-signs",
    featured=True,
    medical=True,
    printable="potty",
    book="habits",
    title="Is my toddler ready to potty train?",
    desc="The readiness signs to watch for, and what to do if you see only one or two.",
    short="Watch your child, not the calendar. Readiness depends on milestones, and many children show the signs somewhere between 18 and 30 months.",
    sections=[
        {
            "h": "Signs your toddler may be ready",
            "points": [
                "Stays dry for about two hours at a time, or wakes up dry after a nap.",
                "Shows you they are about to pee or poop, by grunting, squatting or going quiet.",
                "Follows a simple direction, like \u201cBring me your shoes.\u201d",
                "Can walk to the bathroom and help pull pants down and up.",
                "Dislikes a wet diaper, asks about the potty or asks for big-kid underwear.",
            ],
        },
        {
            "h": "If you see only one or two signs",
            "p": [
                "Wait a few weeks and look again. Starting before a child is ready can turn the potty into a power struggle.",
                "It also helps to wait for a calm stretch. A new baby, a move or a new childcare can make learning harder.",
            ],
        },
    ],
    tonight="Let your toddler give a favorite stuffed animal a \u201cpotty turn\u201d before bath, then cheer for it.",
    why=[
        (
            "Readiness signs: dry for about two hours, shows signs before going, follows directions, helps undress, dislikes wet diapers.",
            [
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/ages-stages/toddler/toilet-training/Pages/The-Right-Age-to-Toilet-Train.aspx",
                ),
                (
                    "Mayo Clinic",
                    "https://www.mayoclinic.org/healthy-lifestyle/infant-and-toddler-health/in-depth/potty-training/art-20045230",
                ),
            ],
        ),
        (
            "Most children show readiness between about 18 and 30 months.",
            [
                ("MedlinePlus", "https://medlineplus.gov/ency/patientinstructions/000944.htm"),
                (
                    "Merck Manual",
                    "https://www.merckmanuals.com/en-ca/home/children-s-health-issues/health-supervision-of-well-children/toilet-training",
                ),
            ],
        ),
        (
            "Wait for a calm stretch, away from a move or a new baby.",
            [
                (
                    "Nationwide Children's Hospital",
                    "https://www.nationwidechildrens.org/conditions/health-library/toilet-training",
                ),
                (
                    "Cleveland Clinic",
                    "https://health.clevelandclinic.org/the-best-potty-training-tips",
                ),
            ],
        ),
    ],
)

add(
    pillar="potty",
    medical=True,
    slug="its-potty-time",
    featured=True,
    printable="potty",
    book="habits",
    title="Say \u201cIt's potty time\u201d instead of asking",
    desc="Why \u201cDo you need to go?\u201d usually gets a NO, and what to say instead.",
    short="Tell, don't ask. \u201cIt's potty time\u201d works better than \u201cDo you need to go?\u201d, which a toddler will often answer with \u201cNo!\u201d",
    sections=[
        {
            "h": "Why asking backfires",
            "p": [
                "A question invites a no. A calm, friendly statement sets the routine, and your child still decides what their body does once they sit.",
            ],
        },
        {
            "h": "What to say",
            "steps": [
                "\u201cIt's potty time.\u201d Say it at set times: after waking, after meals and before going out.",
                "\u201cLet's go try.\u201d Make it a short visit, not a test.",
                "\u201cYou can tell me when you need to go.\u201d Praise them every time they do.",
                "\u201cGreat sitting!\u201d Praise the try, even when nothing comes out.",
            ],
        },
    ],
    tonight="Let your toddler pick the potty-time word for the house, like \u201cPotty party!\u201d, and use it all week.",
    why=[
        (
            "Prompt (\u201cIt's time to sit on the potty\u201d) rather than ask.",
            [
                (
                    "PBS KIDS for Parents",
                    "https://www.pbs.org/parents/thrive/9-things-to-say-during-potty-training",
                ),
                (
                    "Nationwide Children's Hospital",
                    "https://www.nationwidechildrens.org/family-resources-education/700childrens/2018/03/6-things-every-parent-should-know-about-toilet-training",
                ),
            ],
        ),
        (
            "Praise your child for telling you they need to go.",
            [
                ("MedlinePlus", "https://medlineplus.gov/ency/patientinstructions/000944.htm"),
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/ages-stages/toddler/toilet-training/Pages/Praise-and-Reward-Your-Childs-Success.aspx",
                ),
            ],
        ),
    ],
)

add(
    pillar="potty",
    medical=True,
    slug="nothing-comes-out",
    featured=True,
    printable="potty",
    book="habits",
    title="When nothing comes out: short sits, no pressure",
    desc="How long to sit, how to help a toddler relax, and why you praise the sitting anyway.",
    short="Keep sits to about 3 to 5 minutes, sit with your child, and praise the sitting even when nothing happens. If your child holds in poop or has hard or painful poops, ask your pediatrician.",
    moment="Lilyan sat on the potty again and again, and many times nothing came out. We learned to praise the sitting and try again later.",
    sections=[
        {
            "h": "What helps",
            "steps": [
                "Sit for about 3 to 5 minutes. That is long enough to feel the urge, but short enough not to feel like a punishment.",
                "Stay with them. Read a short book together while they sit.",
                "When time is up, say \u201cGreat sitting!\u201d and move on, whatever happened.",
                "Try again at the next natural time, like after a meal.",
                "Never force a child to stay on the potty.",
            ],
        },
    ],
    tonight="Read one short book on the potty, and let the last page be the signal that sitting time is over.",
    why=[
        (
            "Sits of about 3 to 5 minutes; longer sits can feel like punishment.",
            [
                (
                    "Nationwide Children's Hospital",
                    "https://www.nationwidechildrens.org/family-resources-education/700childrens/2018/03/6-things-every-parent-should-know-about-toilet-training",
                ),
                (
                    "Seattle Children's, potty training",
                    "https://www.seattlechildrens.org/health-safety/parenting/toliet-potty-training/",
                ),
                (
                    "Mayo Clinic, potty training",
                    "https://www.mayoclinic.org/healthy-lifestyle/infant-and-toddler-health/in-depth/potty-training/art-20045230",
                ),
            ],
        ),
        (
            "Praise sitting on the potty, even when nothing happens.",
            [
                (
                    "Seattle Children's",
                    "https://www.seattlechildrens.org/health-safety/parenting/toliet-potty-training/",
                ),
                ("MedlinePlus", "https://medlineplus.gov/ency/patientinstructions/000944.htm"),
            ],
        ),
        (
            "Sit with your child, and books during sits are fine; never force them to stay.",
            [
                (
                    "Nationwide Children's, pooping fears",
                    "https://www.nationwidechildrens.org/family-resources-education/700childrens/2021/06/pooping-scary-potty-trained-kids",
                ),
                (
                    "University of Utah Health",
                    "https://healthcare.utah.edu/the-scope/kids-zone/all/2025/06/potty-training-tips-help-your-child-succeed",
                ),
            ],
        ),
    ],
)

add(
    pillar="potty",
    medical=True,
    slug="accidents-and-refusals",
    featured=True,
    printable="potty",
    book="habits",
    title="Potty accidents and refusals: stay calm, offer two choices",
    desc="What to do when your toddler refuses the potty or has an accident after learning.",
    short="Accidents are a normal part of learning. Stay calm, clean up together, and turn a standoff into two small choices. If your child holds in poop or has hard or painful poops, ask your pediatrician.",
    moment="Lilyan once refused the potty for hours while drinking a lot. It ended in a tantrum and a puddle on the floor, twice. Staying calm and cleaning up together is what got us through.",
    sections=[
        {
            "h": "When there is an accident",
            "steps": [
                "Stay calm. Say \u201cThat's okay. Pee goes in the potty,\u201d in a plain voice.",
                "Clean up together. Your child can help, as a job, not a punishment.",
                "Skip words like dirty, naughty or stinky. Shame tends to bring more accidents.",
                "Expect setbacks, even after your child seems trained. They are common.",
            ],
        },
        {
            "h": "When there is a standoff",
            "steps": [
                "Step back. You cannot make a child pee or poop, and pushing turns it into a power struggle.",
                "Offer two small choices: \u201cHop like a bunny or stomp like a dinosaur to the potty?\u201d",
                "If the refusing goes on for days, take a break for a few weeks and try again.",
            ],
        },
    ],
    tonight="Practice the two-choice trick on something easy, like \u201cBlue cup or green cup?\u201d, so it feels like a game before you need it.",
    why=[
        (
            "Accidents are normal; stay calm and do not punish.",
            [
                ("Mayo Clinic", "https://www.mayoclinic.org/health/potty-training/cc00060"),
                (
                    "Mount Sinai Parenting Center",
                    "https://parenting.mountsinai.org/tip-of-the-week/preparing-for-accidents-2",
                ),
            ],
        ),
        (
            "Shame can increase accidents and resistance; avoid negative words.",
            [
                (
                    "Mount Sinai Parenting Center",
                    "https://parenting.mountsinai.org/tip-of-the-week/accidents-are-part-of-the-process",
                ),
                (
                    "Seattle Children's",
                    "https://www.seattlechildrens.org/health-safety/parenting/toliet-potty-training/",
                ),
            ],
        ),
        (
            "Setbacks after training are common.",
            [
                (
                    "Cleveland Clinic",
                    "https://health.clevelandclinic.org/the-best-potty-training-tips",
                ),
                (
                    "PBS KIDS for Parents",
                    "https://www.pbs.org/parents/thrive/what-to-do-when-your-toddler-suddenly-stops-potty-training",
                ),
            ],
        ),
        (
            "Never force sitting or get into power struggles; offer choices.",
            [
                (
                    "Mount Sinai, toilet training approaches",
                    "https://parenting.mountsinai.org/providers/wp-content/uploads/2023/10/Toilet-Training-Approaches-2.pdf",
                ),
                (
                    "American Academy of Pediatrics (HealthyChildren.org)",
                    "https://www.healthychildren.org/English/ages-stages/toddler/toilet-training/Pages/Praise-and-Reward-Your-Childs-Success.aspx",
                ),
            ],
        ),
        (
            "If resistance lasts for days, pause for a few weeks.",
            [
                (
                    "Merck Manual",
                    "https://www.merckmanuals.com/en-ca/home/children-s-health-issues/health-supervision-of-well-children/toilet-training",
                ),
                (
                    "Nationwide Children's Hospital",
                    "https://www.nationwidechildrens.org/family-resources-education/700childrens/2018/03/6-things-every-parent-should-know-about-toilet-training",
                ),
            ],
        ),
    ],
)

add(
    pillar="potty",
    medical=True,
    slug="bedtime-potty-stall",
    printable="bedtime",
    book="habits",
    title="\u201cI need to go potty!\u201d The bedtime stall and the one-time potty pass",
    desc="Why newly trained toddlers use the potty to stretch out bedtime, and a simple fix.",
    short="Make a potty stop part of the bedtime routine. After lights out, allow one trip with a \u201cpotty pass\u201d, and keep any trips short and boring. If your child really needs to go again, let them, and ask your pediatrician if night trips suddenly increase or hurt.",
    moment="Once Lilyan learned the potty, \u201cI need to go potty!\u201d became her favorite way to stretch out bedtime.",
    sections=[
        {
            "h": "Why it happens",
            "p": [
                "Asking to go is actually a great sign: it is the last step of learning the potty. Toddlers also quickly learn that it gets them out of bed and gets a grown-up's attention.",
            ],
        },
        {
            "h": "The fix",
            "steps": [
                "Build a potty stop into the bedtime routine, right before the story.",
                "Put one card under the pillow: the potty pass. Your child hands it over to use one trip after lights out. Our free bedtime kit has two printable passes you can use.",
                "Keep that trip quiet and boring: no chatting, no games, straight back to bed.",
            ],
        },
    ],
    tonight="Let your toddler decorate the potty pass card with stickers before bed.",
    why=[
        (
            "Add a potty stop to the bedtime routine.",
            [
                (
                    "The Sleep Lady",
                    "https://sleeplady.com/baby-sleep/is-potty-training-ruining-your-childs-sleep/",
                ),
                (
                    "Huckleberry",
                    "https://huckleberrycare.com/blog/potty-training-and-toddler-sleep-routine-finding-the-balance",
                ),
            ],
        ),
        (
            "Allow one potty trip after lights out with a card or pass.",
            [
                (
                    "Brett Kuhn, PhD, BabySleep.com",
                    "https://www.babysleep.com/sleep-advice/my-toddler-asks-to-go-to-the-potty-after-lights-out-what-should-i-do/",
                ),
                ("Sleep Sense", "https://sleepsense.net/?p=8868"),
            ],
        ),
        (
            "Keep night trips boring, because attention is the prize.",
            [
                (
                    "The Sleep Lady",
                    "https://sleeplady.com/toddler-sleep-problems/is-potty-training-ruining-your-childs-sleep/4/",
                ),
                (
                    "Brett Kuhn, PhD, BabySleep.com",
                    "https://www.babysleep.com/sleep-advice/my-toddler-asks-to-go-to-the-potty-after-lights-out-what-should-i-do/",
                ),
            ],
        ),
    ],
)

add(
    pillar="potty",
    medical=True,
    slug="scary-auto-flush",
    printable="potty",
    book="habits",
    title="Scared of loud public toilets? The sticky note trick",
    desc="How to keep an automatic flush from scaring a newly trained toddler.",
    short="Carry sticky notes. Cover the automatic-flush sensor before your toddler sits, then let them flush when they are ready, or after they leave the stall.",
    sections=[
        {
            "h": "Why toilets are scary",
            "p": [
                "A sudden, loud flush under a small child is a real shock. Some toddlers also worry they could fall in or be flushed away, and one bad flush can make them hold it for the rest of the outing.",
            ],
        },
        {
            "h": "What helps",
            "steps": [
                "Keep a few sticky notes in your bag.",
                "Cover the sensor and tell your child it won't flush while they sit.",
                "Never flush while they are sitting on the toilet.",
                "Let them flush themselves later, or wait until they are out of the stall and can cover their ears.",
            ],
        },
    ],
    tonight="Practice at home: let your toddler press your own toilet's flush and wave bye-bye, so flushing is something they control.",
    why=[
        (
            "Cover the automatic-flush sensor with a sticky note.",
            [
                (
                    "Today's Parent",
                    "https://www.todaysparent.com/kids/tips-for-surviving-public-toilets-with-your-kid/",
                ),
                ("Busy Toddler", "https://busytoddler.com/fear-of-automatic-toilets/"),
            ],
        ),
        (
            "Some children fear falling in or being flushed; let them flush to feel in control, and don't flush while they sit.",
            [
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/ages-stages/toddler/toilet-training/Pages/Praise-and-Reward-Your-Childs-Success.aspx",
                ),
                (
                    "Nationwide Children's Hospital",
                    "https://www.nationwidechildrens.org/conditions/health-library/toilet-training",
                ),
            ],
        ),
    ],
)

# ---------- Bedtime and sleep ----------

add(
    pillar="bedtime",
    slug="how-much-sleep",
    featured=True,
    medical=True,
    printable="bedtime-kit",
    book="habits",
    title="How much sleep does a toddler need?",
    desc="Sleep hours for ages 1 to 5, naps included, and what to do with the numbers.",
    short="From 1 to 2 years, 11 to 14 hours a day. From 3 to 5 years, 10 to 13 hours. Both counts include naps.",
    sections=[
        {
            "h": "Using the numbers",
            "p": [
                "Count back from wake-up time. A 1- or 2-year-old who wakes at 7 a.m. and naps for two hours reaches the range with a bedtime between 7 and 8 p.m.",
                "These are ranges, not targets. If you are worried about your child's sleep, ask your pediatrician.",
            ],
        },
        {
            "h": "Help sleep come easier",
            "points": [
                "Keep the same bedtime every night, weekends too.",
                "Turn screens off an hour before bed, and keep them out of the bedroom.",
            ],
        },
    ],
    tonight="Make a \u201csleepy countdown\u201d: at screens-off time, your toddler says goodnight to the TV or tablet.",
    why=[
        (
            "Sleep needs: 11 to 14 hours at 1 to 2 years, 10 to 13 hours at 3 to 5 years, naps included.",
            [
                (
                    "American Academy of Sleep Medicine",
                    "https://aasm.org/advocacy/position-statements/child-sleep-duration-health-advisory/",
                ),
                (
                    "Sleep Foundation",
                    "https://www.sleepfoundation.org/how-sleep-works/how-much-sleep",
                ),
            ],
        ),
        (
            "Keep a regular bedtime.",
            [
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/healthy-living/sleep/Pages/bedtime-trouble.aspx",
                ),
                (
                    "Children's Hospital Colorado",
                    "https://www.childrenscolorado.org/conditions-and-advice/parenting/parenting-articles/get-kids-fall-asleep/",
                ),
            ],
        ),
        (
            "Screens off an hour before bed helped toddlers sleep in a 2024 study.",
            [
                (
                    "HealthDay on JAMA Pediatrics",
                    "https://www.drugs.com/news/removing-screen-time-one-hour-before-bed-aids-toddlers-sleep-121975.html",
                ),
                (
                    "First Things First",
                    "https://www.firstthingsfirst.org/first-things/sleep-better-screen-free-bedtime/",
                ),
            ],
        ),
        (
            "Keep screens out of the bedroom.",
            [
                ("Utah WIC (AAP guidance)", "https://wic.utah.gov/?p=1491"),
                (
                    "Common Sense Media",
                    "https://www.commonsensemedia.org/articles/how-to-help-kids-balance-phones-and-screens-with-sleep",
                ),
            ],
        ),
    ],
)

add(
    pillar="bedtime",
    slug="one-more-story",
    printable="bedtime",
    book="habits",
    title="\u201cOne more story!\u201d How to end bedtime stalling",
    desc="Set the number, build the usual requests into the routine, and keep it short.",
    short="Decide the numbers before bedtime starts, like two books and one song, and fit the usual asks into the routine. When it is open-ended, toddlers ask for one more.",
    sections=[
        {
            "h": "What helps",
            "steps": [
                "Pick the numbers ahead of time: two books, one song, one hug.",
                "Say it out loud: \u201cThis is our last story.\u201d",
                "Do the drink and the potty stop before the books, every night.",
                "Give small choices inside the routine: \u201cThis book or that one?\u201d",
                "Keep the routine short and in the same order. Long routines push bedtime later.",
                "If the asks keep coming, answer kindly and the same way: \u201cIt\u2019s sleep time now.\u201d",
            ],
        },
    ],
    tonight="Tonight, tell your toddler the plan before you start: \u201cTwo books, one song, then lights out.\u201d",
    why=[
        (
            "A bedtime routine with set numbers works better than an open-ended one, which invites \u201cone more.\u201d",
            [
                (
                    "St. Luke\u2019s Hospital, pediatric sleep handout",
                    "https://WWW.STLUKES-STL.COM/services/sleep-medicine/documents/pediatricsleep/bedtime.pdf",
                ),
                ("Huckleberry (reviewed by a pediatrician)", "https://huckleberrycare.com/blog/sleep-resistance-in-kids"),
            ],
        ),
        (
            "Fit the usual requests, like a last drink, into the routine before lights out.",
            [
                ("Huckleberry", "https://huckleberrycare.com/blog/sleep-resistance-in-kids"),
                (
                    "University Hospitals (Cleveland)",
                    "https://www.uhhospitals.org/blog/articles/2022/03/how-to-stop-having-bedtime-battles-with-your-toddler",
                ),
            ],
        ),
        (
            "Keep the routine short and predictable; long routines delay bedtime.",
            [
                (
                    "University Hospitals (Cleveland)",
                    "https://www.uhhospitals.org/blog/articles/2022/03/how-to-stop-having-bedtime-battles-with-your-toddler",
                ),
                (
                    "Alberta Health Services, MyHealth Alberta",
                    "https://myhealth.alberta.ca/health/AfterCareInformation/pages/conditions.aspx?hwid=acj2107",
                ),
            ],
        ),
        (
            "Offer small choices inside the bedtime routine.",
            [
                (
                    "Alberta Health Services, MyHealth Alberta",
                    "https://myhealth.alberta.ca/health/AfterCareInformation/pages/conditions.aspx?hwid=acj2107",
                ),
                ("Calm (clinically reviewed)", "https://www.calm.com/blog/toddler-bedtime-routine"),
            ],
        ),
    ],
)


add(
    pillar="bedtime",
    slug="bedtime-routine",
    featured=True,
    printable="bedtime",
    book="habits",
    title="A bedtime routine that sticks",
    desc="Same steps, same order, a picture chart and two good choices.",
    short="Do the same few calm steps, in the same order, at about the same time each night. The time can shift a little; the order should not.",
    moment="At our house, a Squish story comes at the very end of the same routine every night.",
    sections=[
        {
            "h": "How to build it",
            "steps": [
                "Pick a bedtime and keep it.",
                "Choose a few calm steps, like bath, pajamas, teeth and one story. Our chart has seven small ones your toddler can check off.",
                "Put the steps on a picture chart, so your toddler can see what comes next.",
                "Give two good choices inside the routine: \u201cBlue pajamas or the dinosaur ones?\u201d",
                "Expect practice, not perfection. A new routine takes time, so keep going.",
            ],
        },
    ],
    tonight="Let your toddler tuck a stuffed animal into bed first and \u201cread\u201d it the routine chart.",
    why=[
        (
            "Same steps in the same order; the timing can shift.",
            [
                (
                    "Toronto Public Health",
                    "https://www.toronto.ca/community-people/children-parenting/pregnancy-and-parenting/parenting/positive-parenting/establishing-healthy-routines-0-6-years/",
                ),
                (
                    "ZERO TO THREE",
                    "https://www.zerotothree.org/resource/rituals-and-routines-supporting-infants-and-toddlers-and-their-families/",
                ),
            ],
        ),
        (
            "A calm, quiet routine, such as bath, teeth and a story.",
            [
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/healthy-living/emotional-wellness/Building-Resilience/Pages/Creating-Positive-Experiences-for-Toddlers-&-Preschool-Age-Children.aspx",
                ),
                (
                    "Children's Hospital Colorado",
                    "https://www.childrenscolorado.org/conditions-and-advice/parenting/parenting-articles/get-kids-fall-asleep/",
                ),
            ],
        ),
        (
            "Picture schedules help young children follow routines.",
            [
                (
                    "Pyramid Model, visual supports",
                    "https://ecep.uark.edu/_resources/pdf_other/gbm/15_l2_visual_supports_for_routines.pdf",
                ),
                (
                    "Sesame Workshop",
                    "https://sesameworkshop.org/resources/visual-schedules-for-children/",
                ),
            ],
        ),
        (
            "New habits take time; be patient.",
            [
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/healthy-living/sleep/Pages/bedtime-trouble.aspx",
                ),
                (
                    "ZERO TO THREE",
                    "https://www.zerotothree.org/resource/the-practical-magic-of-daily-routines/",
                ),
            ],
        ),
    ],
)

# ---------- Daily routines ----------

add(
    pillar="routines",
    slug="why-routines",
    printable="morning",
    book="habits",
    title="Why routines cut down on meltdowns",
    desc="How knowing what comes next helps a toddler, and how to make routines their own.",
    short="When toddlers know what comes next, there are fewer surprises to fight about. A simple, repeated routine gives them that.",
    sections=[
        {
            "h": "Make it theirs",
            "steps": [
                "Keep the steps the same each day, in the same order.",
                "Show the steps in pictures, and let your toddler point to the next one.",
                "Give your child a real job in the routine, like turning off the light.",
                "Praise the exact thing they did: \u201cYou put your shoes by the door!\u201d",
            ],
        },
    ],
    tonight="Tonight, ask your toddler to be the \u201cboss\u201d of tomorrow's chart and point to each step.",
    why=[
        (
            "Routines help young children know what to expect, with fewer conflicts.",
            [
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/healthy-living/growing-healthy/Pages/toddler-parenting.aspx",
                ),
                (
                    "PBS KIDS for Parents (ZERO TO THREE)",
                    "https://www.pbs.org/parents/thrive/the-power-of-routines",
                ),
            ],
        ),
        (
            "Involve your child in the routine.",
            [
                (
                    "ZERO TO THREE",
                    "https://www.zerotothree.org/resource/the-practical-magic-of-daily-routines/",
                ),
                (
                    "OHSU, visual schedules",
                    "https://www.ohsu.edu/sites/default/files/2023-06/Visual%20Schedule.pdf",
                ),
            ],
        ),
        (
            "Specific praise works better than general praise.",
            [
                ("CDC", "https://cdc.gov/parenting-toddlers/communication/praise.html"),
                (
                    "Psychology Today",
                    "https://psychologytoday.com/us/blog/parenting-translator/202203/should-parents-praise-their-children",
                ),
            ],
        ),
    ],
)

add(
    pillar="routines",
    slug="mornings",
    printable="morning",
    book="habits",
    title="Smoother mornings with a toddler",
    desc="A picture chart and a little prep the night before can take the rush out of mornings.",
    short="Show the morning steps in pictures so your toddler can see what comes next, and make the small decisions the night before.",
    sections=[
        {
            "h": "What helps",
            "steps": [
                "Keep it short: potty, get dressed, breakfast, teeth, shoes.",
                "Show each step as a picture, in order, at your toddler\u2019s eye level.",
                "Let your toddler move a marker or tick a box after each step.",
                "The night before, pick two outfits and let your toddler choose one.",
                "Put shoes and the bag by the door before bed.",
            ],
        },
    ],
    tonight="Before bed, let your toddler pick tomorrow\u2019s shirt from two and set it out together.",
    why=[
        (
            "A picture checklist of the steps helps young children follow a morning routine.",
            [
                (
                    "PBS KIDS for Parents",
                    "https://www.pbs.org/parents/thrive/10-ideas-for-a-calming-morning-routine",
                ),
                (
                    "University of Wisconsin-Madison Extension",
                    "https://parenting.extension.wisc.edu/articles/routines",
                ),
            ],
        ),
        (
            "Doing some choosing and prep the night before saves time in the morning; keep young children to two choices.",
            [
                (
                    "Arlington Public Schools, occupational therapy tip sheet",
                    "https://aps2016.apsva.us/wp-content/uploads/2020/07/Morning-Routine-Tip-Sheet.pdf",
                ),
                (
                    "PNC Grow Up Great",
                    "https://www.pnc.com/en/about-pnc/corporate-responsibility/grow-up-great/everyday-learning-tips/morning-tips.html",
                ),
            ],
        ),
    ],
)


add(
    pillar="routines",
    slug="cleanup",
    book="habits",
    title="Cleanup time without the battle",
    desc="Songs, big bins and fewer toys out make cleanup easier for toddlers.",
    short="Clean up together to a song, give every toy a big, easy bin, and keep fewer toys out so the job is small enough to finish.",
    sections=[
        {
            "h": "What helps",
            "steps": [
                "Start with you: pick up a toy and say \u201cYour turn!\u201d",
                "Sing the same cleanup song each time, or race to finish before it ends.",
                "Use a few big bins with a picture on the front, so every toy has a home.",
                "Keep fewer toys out. Swap some into a closet box and rotate them.",
                "Praise the exact thing: \u201cYou put all the cars in the bin!\u201d",
            ],
        },
    ],
    tonight="Pick one cleanup song tonight and sing it every time the blocks go back in the bin.",
    why=[
        (
            "Singing a song, or racing to finish before it ends, helps toddlers join in with cleanup.",
            [
                (
                    "New Jersey Department of Education, preschool tip sheet",
                    "https://www.nj.gov/education/specialed/programs/prekdisabilities/document/challenging_cleaning_english.pdf",
                ),
                (
                    "State Library of Queensland, First 5 Forever",
                    "https://www.slq.qld.gov.au/first5forever/blog/brain-boosting-magic-tidying",
                ),
            ],
        ),
        (
            "A few big bins and fewer toys out make cleanup easier; rotate toys in and out.",
            [
                (
                    "New Jersey Department of Education, preschool tip sheet",
                    "https://www.nj.gov/education/specialed/programs/prekdisabilities/document/challenging_cleaning_english.pdf",
                ),
                ("Justice Resource Institute", "https://jri.org/?p=2986"),
            ],
        ),
        (
            "Young toddlers learn cleanup by copying you, so do it together.",
            [
                (
                    "Motherly (Montessori teachers)",
                    "https://mother.ly/parenting/how-montessori-teachers-get-kids-to-clean-up-their-toys",
                ),
                ("Today\u2019s Parent", "https://www.todaysparent.com/toddler/toddler-behaviour/tidy-toddlers/"),
            ],
        ),
    ],
)


add(
    pillar="routines",
    slug="time-to-go",
    book="habits",
    title="Time to go: leaving the park without a meltdown",
    desc="Warnings, one last turn and first-then words help toddlers switch from fun to the next thing.",
    short="Give a warning before it is time to go, offer one last turn, then talk about what comes next. If they still will not move, it is okay to carry them kindly.",
    sections=[
        {
            "h": "What helps",
            "steps": [
                "Give a heads-up: \u201cFive more minutes, then we go home.\u201d",
                "Use a timer so the timer, not you, says when play is over.",
                "Offer one last turn: \u201cOne more slide, then shoes on.\u201d",
                "Use first-then words: \u201cFirst car seat, then your snack.\u201d",
                "Use the same words every time, so leaving becomes a routine.",
                "Still stuck? Say \u201cLeaving is hard. I\u2019ll help you,\u201d and carry them calmly.",
            ],
        },
    ],
    tonight="Pick one leaving phrase, like \u201cOne more, then bye-bye, park!\u201d, and use it every time this week.",
    why=[
        (
            "A warning before a change, like \u201cfive more minutes,\u201d helps children get ready to stop.",
            [
                ("Raising Children Network (Australia)", "https://raisingchildren.net.au/toddlers/behaviour/behaviour-management-tips-tools/transitions"),
                ("Mount Sinai Parenting Center", "https://parenting.mountsinai.org/parent-guide/handling-transitions"),
            ],
        ),
        (
            "A timer helps children see when an activity will end.",
            [
                ("University of Kansas, PRISM resource", "https://prism.ku.edu/wp-content/uploads/2021/07/Resource-Helping-Children-Transition.pdf"),
                ("Mount Sinai Parenting Center", "https://parenting.mountsinai.org/parent-guide/handling-transitions"),
            ],
        ),
        (
            "First-then language links the thing to stop with something the child likes next.",
            [
                ("University of Kansas, PRISM resource", "https://prism.ku.edu/wp-content/uploads/2021/07/Resource-Helping-Children-Transition.pdf"),
                ("Raising Children Network (Australia)", "https://raisingchildren.net.au/preschoolers/behaviour/behaviour-management-tips-tools/transitions"),
            ],
        ),
        (
            "Offering one or two more turns before leaving makes the end feel fair.",
            [
                ("Lovevery", "https://lovevery.com/community/blog/child-development/when-its-time-to-leave-and-your-toddler-wont-go/"),
                ("Raising Children Network (Australia)", "https://raisingchildren.net.au/toddlers/behaviour/behaviour-management-tips-tools/transitions"),
            ],
        ),
        (
            "Using the same words and signals each time turns leaving into a routine.",
            [
                ("Mount Sinai Parenting Center", "https://parenting.mountsinai.org/parent-guide/handling-transitions"),
                ("Lovevery", "https://lovevery.com/community/blog/child-development/when-its-time-to-leave-and-your-toddler-wont-go/"),
            ],
        ),
        (
            "If a toddler still will not leave, it is okay to name the feeling and carry them out calmly.",
            [
                ("Lovevery", "https://lovevery.com/community/blog/child-development/when-its-time-to-leave-and-your-toddler-wont-go/"),
                ("HuffPost UK (toddler expert interview)", "https://huffingtonpost.co.uk/entry/how-to-get-a-toddler-to-leave-the-park_uk_646e078de4b03557393a3a69"),
            ],
        ),
    ],
)


add(
    pillar="routines",
    slug="two-good-choices",
    featured=True,
    printable="morning",
    book="habits",
    title="Two good choices: the getting-dressed trick",
    desc="How offering two options you are happy with turns a battle into a decision.",
    short="Offer two options you are happy with: \u201cRed shirt or blue shirt?\u201d Your toddler gets some control, and the job still gets done.",
    sections=[
        {
            "h": "How to use it",
            "steps": [
                "Pick two choices you are truly fine with. Never offer one you won't allow.",
                "Keep it to two, so the choice is quick.",
                "If they won't choose, choose for them kindly: \u201cI'll pick today, you can pick tomorrow.\u201d",
                "Use it all day: which cup, which book, hop or tiptoe to the car.",
            ],
        },
    ],
    tonight="Lay out two pajamas and let your toddler pick by giving one a high five.",
    why=[
        (
            "Offering limited choices gives toddlers a sense of control.",
            [
                (
                    "PBS KIDS for Parents (ZERO TO THREE)",
                    "https://www.pbs.org/parents/thrive/the-power-of-routines",
                ),
                (
                    "Mount Sinai Parenting Center",
                    "https://parenting.mountsinai.org/tip-of-the-week/toddler-choices-2",
                ),
            ],
        ),
    ],
)

# ---------- Big feelings ----------

add(
    pillar="feelings",
    slug="tantrums",
    title="Tantrums: stay calm, keep them safe, don\u2019t give in",
    desc="Why toddlers melt down, what to do in the moment, and how to see fewer of them.",
    short="Tantrums are a normal part of being 1 to 3. Stay calm, keep everyone safe, and don\u2019t hand over what the tantrum was for. Small choices and fed, rested kids mean fewer meltdowns.",
    sections=[
        {
            "h": "In the moment",
            "steps": [
                "Breathe first. Your calm is what helps them calm down.",
                "Keep everyone safe. Move your child somewhere quiet if they could get hurt.",
                "Name it in a few words: \u201cYou\u2019re mad. You wanted the red cup.\u201d",
                "Hold the line kindly. If the answer was no, it stays no.",
                "When it\u2019s over, hug, move on, and praise the calm.",
            ],
        },
        {
            "h": "Fewer meltdowns tomorrow",
            "p": [
                "Offer small choices all day: \u201cGreen cup or yellow cup?\u201d Keep snacks and naps on time, because tired and hungry toddlers melt down faster. Catch them being good and say so.",
            ],
        },
    ],
    tonight="Pick one thing tomorrow where your toddler gets to choose between two good options, like which cup or which pajamas.",
    why=[
        (
            "Tantrums are a normal part of development and happen most between ages 1 and 3.",
            [
                (
                    "American Academy of Pediatrics (HealthyChildren.org)",
                    "https://www.healthychildren.org/English/family-life/family-dynamics/communication-discipline/Pages/Temper-Tantrums.aspx",
                ),
                (
                    "Nemours KidsHealth",
                    "https://kidshealth.org/en/parents/tantrums.html",
                ),
            ],
        ),
        (
            "Stay calm during a tantrum; yelling back tends to make it worse.",
            [
                (
                    "Mayo Clinic",
                    "https://www.mayoclinic.org/healthy-lifestyle/infant-and-toddler-health/in-depth/tantrum/art-20047845",
                ),
                (
                    "Nemours KidsHealth",
                    "https://kidshealth.org/en/parents/tantrums.html",
                ),
            ],
        ),
        (
            "Giving in to a tantrum rewards it, so tantrums keep happening.",
            [
                (
                    "Mayo Clinic",
                    "https://www.mayoclinic.org/healthy-lifestyle/infant-and-toddler-health/in-depth/tantrum/art-20047845",
                ),
                (
                    "Nemours KidsHealth",
                    "https://kidshealth.org/en/parents/tantrums.html",
                ),
            ],
        ),
        (
            "Offer small choices between two options to give toddlers some control.",
            [
                (
                    "American Academy of Pediatrics (HealthyChildren.org)",
                    "https://www.healthychildren.org/English/family-life/family-dynamics/communication-discipline/Pages/Temper-Tantrums.aspx",
                ),
                (
                    "Mayo Clinic",
                    "https://www.mayoclinic.org/healthy-lifestyle/infant-and-toddler-health/in-depth/tantrum/art-20047845",
                ),
            ],
        ),
        (
            "Being tired, hungry or sick makes tantrums more likely.",
            [
                (
                    "Mayo Clinic",
                    "https://www.mayoclinic.org/healthy-lifestyle/infant-and-toddler-health/in-depth/tantrum/art-20047845",
                ),
                (
                    "MedlinePlus (U.S. National Library of Medicine)",
                    "https://medlineplus.gov/ency/article/001922.htm",
                ),
            ],
        ),
    ],
)


add(
    pillar="feelings",
    slug="sharing",
    title="Why toddlers don\u2019t share yet (and what helps)",
    desc="What to expect at 1 to 3, and how to build sharing with turns, timers and a little planning.",
    short="Not wanting to share is normal for toddlers; the skill grows closer to age 3 and beyond. Start with turns, use a timer so the wait has an end, and put special toys away before friends come over.",
    sections=[
        {
            "h": "What helps",
            "steps": [
                "Say \u201cMy turn, your turn\u201d in everyday play: blocks, book pages, cleanup.",
                "Use a timer for a toy both kids want. When it rings, the toy moves.",
                "Name the hard part: \u201cWaiting is hard. You really want the truck.\u201d",
                "Before a playdate, put one or two special toys away together.",
                "Notice it when it happens: \u201cYou gave her a turn. That was kind.\u201d",
            ],
        },
        {
            "h": "What to expect",
            "p": [
                "Around 2, toddlers may share some of the time, and \u201cMine!\u201d is normal. Turns come before true sharing, and both take a lot of practice with a grown-up nearby.",
            ],
        },
    ],
    tonight="Build a block tower together, one block each, and say \u201cMy turn, your turn\u201d out loud.",
    why=[
        (
            "An unwillingness to share is normal for toddlers; understanding of sharing grows from about age 3.",
            [
                (
                    "ZERO TO THREE",
                    "https://www.zerotothree.org/resource/helping-young-children-with-sharing/",
                ),
                (
                    "Raising Children Network",
                    "https://raisingchildren.net.au/toddlers/behaviour/friends-siblings/sharing",
                ),
            ],
        ),
        (
            "Model taking turns in everyday play, like adding blocks or turning pages.",
            [
                (
                    "ZERO TO THREE",
                    "https://www.zerotothree.org/resources/1605-tuning-in-supporting-sharing",
                ),
                (
                    "Raising Children Network",
                    "https://raisingchildren.net.au/school-age/behaviour/friends-siblings/sharing",
                ),
            ],
        ),
        (
            "A timer can keep turns fair and show when a turn ends.",
            [
                (
                    "ZERO TO THREE",
                    "https://www.zerotothree.org/resource/helping-young-children-with-sharing/",
                ),
                (
                    "Raising Children Network",
                    "https://raisingchildren.net.au/toddlers/behaviour/friends-siblings/sharing",
                ),
            ],
        ),
        (
            "Before a playdate, put away a few special toys that are hard to share.",
            [
                (
                    "Highlights for Parents",
                    "https://parents.highlights.com/its-mine-why-even-generous-toddlers-become-possessive",
                ),
                (
                    "Lovevery",
                    "https://lovevery.eu/community/blog/child-development/is-your-toddler-ready-to-take-turns-and-share/",
                ),
            ],
        ),
    ],
)


add(
    pillar="feelings",
    slug="goodbyes",
    book="habits",
    title="Hard goodbyes: drop-off without the long meltdown",
    desc="A short goodbye ritual, no sneaking out, and an honest time you'll be back help toddlers handle separation.",
    short="Make a short goodbye ritual, like a hug and a high-five, then go. Don't sneak out, and tell them honestly when you'll be back.",
    sections=[
        {
            "h": "What helps",
            "steps": [
                "Pick one goodbye ritual and use it every time: a hug, a kiss and a high-five.",
                "Say when you'll be back in words they know: \u201cafter nap time,\u201d not \u201cin five hours.\u201d",
                "Tell them goodbye, then go. Don't sneak out, even if leaving quietly feels easier.",
                "Keep it short. Lingering makes the hard part last longer.",
                "Come back when you said you would, so the promise means something.",
            ],
        },
    ],
    tonight="Make up your goodbye ritual together tonight, and practice it once before bed.",
    why=[
        (
            "A short goodbye ritual helps, and the parting itself should be quick.",
            [
                ("Child Mind Institute", "https://childmind.org/article/separation-issues-in-young-children/"),
                ("HealthyChildren.org (American Academy of Pediatrics)", "https://www.healthychildren.org/English/ages-stages/toddler/pages/soothing-your-childs-separation-anxiety.aspx"),
            ],
        ),
        (
            "Don\u2019t sneak out; a clear goodbye helps your child learns what to expect.",
            [
                ("First Things First (Arizona)", "https://www.firstthingsfirst.org/az-new-parent-guide/caring-for-your-toddler/when-goodbyes-feel-big/"),
                ("Psychology Today (Parenting Translator)", "https://www.psychologytoday.com/us/blog/parenting-translator/202209/research-backed-ways-to-support-separation-anxiety"),
            ],
        ),
        (
            "Be honest about when you'll be back, and keep that promise.",
            [
                ("Child Mind Institute", "https://childmind.org/article/separation-issues-in-young-children/"),
                ("HealthyChildren.org (American Academy of Pediatrics)", "https://www.healthychildren.org/English/ages-stages/toddler/pages/soothing-your-childs-separation-anxiety.aspx"),
            ],
        ),
    ],
)


add(
    pillar="feelings",
    slug="name-the-feeling",
    featured=True,
    title="Name the feeling, then hold the limit",
    desc="How to help a toddler through a big feeling without giving in.",
    short="Notice the feeling, name it out loud in simple words, and say that it is okay to feel it. Then hold the limit on the behavior.",
    sections=[
        {
            "h": "In the moment",
            "steps": [
                "Stay calm and keep everyone safe first.",
                "Name it: \u201cYour tower fell. You feel angry.\u201d",
                "Accept it: \u201cIt's okay to feel angry.\u201d",
                "Hold the limit: \u201cI won't let you throw blocks. You can stomp your feet.\u201d",
                "When they are calm, help find a fix together.",
            ],
        },
        {
            "h": "Between the hard moments",
            "p": [
                "Name your own feelings out loud too: \u201cI feel frustrated, so I'm taking a big breath.\u201d A feelings chart with faces lets toddlers point to a feeling before they have the word.",
            ],
        },
    ],
    tonight="Make faces in the mirror together: happy, sad, angry, surprised. Let your toddler guess each one.",
    why=[
        (
            "Notice and name emotions with simple words; accept all feelings; set limits on behavior.",
            [
                (
                    "CDC",
                    "https://cdc.gov/parenting-toddlers/noticing-and-naming/emotion-coaching.html",
                ),
                (
                    "NHS Start for Life",
                    "https://www.nhs.uk/best-start-in-life/toddler/help-your-toddler-with-their-emotions/",
                ),
            ],
        ),
        (
            "Name your own feelings, and use words or pictures to help children name theirs.",
            [
                (
                    "Head Start",
                    "https://headstart.gov/publication/teaching-your-child-about-feelings",
                ),
                (
                    "CDC",
                    "https://cdc.gov/parenting-toddlers/noticing-and-naming/emotion-coaching.html",
                ),
            ],
        ),
    ],
)

add(
    pillar="feelings",
    slug="expectation-gap",
    featured=True,
    title="What toddlers can't do yet: the expectation gap",
    desc="Why self-control comes later than most parents think, and what to do meanwhile.",
    short="Real self-control starts developing at about 3\u00bd to 4 years. Before that, toddlers need us to help them stop, wait and share.",
    sections=[
        {
            "h": "The gap",
            "p": [
                "In a national survey of 2,200 parents, 56 percent thought children could resist doing something forbidden before age 3. Brain research says that skill starts later and takes years to become steady.",
                "So when a two-year-old grabs the thing you just said no to, it is usually not defiance. The part of the brain that puts on the brakes is still being built.",
            ],
        },
        {
            "h": "What helps meanwhile",
            "points": [
                "Move the temptation, instead of repeating \u201cDon't touch.\u201d",
                "Say what to do: \u201cFeet on the floor,\u201d instead of \u201cDon\u2019t climb.\u201d",
                "Play stop-and-go games, like freeze dance, to practice the brakes.",
            ],
        },
    ],
    tonight="Play freeze dance: music on, dance; music off, freeze like Squish!",
    why=[
        (
            "56 percent of parents believe children have this impulse control before age 3; it starts developing at 3\u00bd to 4.",
            [
                (
                    "PBS KIDS for Parents",
                    "https://www.pbs.org/parents/thrive/toddlers-and-self-control-a-survival-guide-for-parents",
                ),
                (
                    "ZERO TO THREE",
                    "https://www.zerotothree.org/resource/toddlers-and-self-control-a-survival-guide-for-parents/",
                ),
            ],
        ),
        (
            "Children have little self-control, such as taking turns and sharing, before 3\u00bd to 4.",
            [
                (
                    "ZERO TO THREE, parent takeaways",
                    "https://zerotothree.org/resource/takeaways-for-parents-from-the-national-parent-survey",
                ),
                (
                    "PBS KIDS for Parents",
                    "https://www.pbs.org/parents/thrive/toddlers-and-self-control-a-survival-guide-for-parents",
                ),
            ],
        ),
    ],
)

add(
    pillar="feelings",
    slug="waiting-and-turns",
    title="Waiting and taking turns",
    desc="Simple turn-taking games that help toddlers practice waiting.",
    short="Practice with short, two-person games, like rolling a ball back and forth. Waiting is a skill, and games are the easiest place to learn it.",
    sections=[
        {
            "h": "Games to try",
            "steps": [
                "Roll a ball back and forth and say \u201cMy turn, your turn.\u201d",
                "Stack blocks together, one each.",
                "Use a sand timer so the wait has an end your toddler can see.",
                "Keep the first games short, with just two players.",
            ],
        },
    ],
    tonight="Take turns adding one silly noise each to a \u201cnoise tower\u201d: moo, beep, pop!",
    why=[
        (
            "Simple turn-taking games help toddlers practice waiting; start short with two players.",
            [
                (
                    "Naitre et grandir",
                    "https://naitreetgrandir.com/en/step/1-3-years/behaviour/learning-to-take-turns",
                ),
                (
                    "PBS KIDS for Parents",
                    "https://www.pbs.org/parents/thrive/helping-kids-learn-to-take-turns-and-practice-waiting",
                ),
            ],
        ),
    ],
)

# ---------- Reading together ----------

add(
    pillar="reading",
    slug="read-so-they-talk-back",
    featured=True,
    book="colors",
    title="Read so they talk back",
    desc="Dialogic reading: small prompts that turn story time into a conversation.",
    short="Ask, wait, add a little, and ask again. Turning the book into a back-and-forth gives toddlers more chances to talk.",
    sections=[
        {
            "h": "The PEER steps",
            "steps": [
                "Prompt: ask something about the page. \u201cWhat's that?\u201d",
                "Evaluate: \u201cYes, a red apple!\u201d",
                "Expand: add a word or two. \u201cA big, shiny red apple.\u201d",
                "Repeat: ask again so they can use the new words.",
            ],
        },
        {
            "h": "Keep it fun",
            "p": [
                "Read the book straight through the first time. After that, try a prompt on most pages, but stop before it feels like a quiz.",
            ],
        },
    ],
    tonight="On one page tonight, let your toddler be the reader and you ask the questions.",
    why=[
        (
            "Dialogic reading uses PEER prompts on most pages after the first read; keep it fun.",
            [
                (
                    "Reading Rockets",
                    "https://www.readingrockets.org/topics/early-literacy-development/articles/dialogic-reading-effective-way-read-aloud-young-children",
                ),
                (
                    "Southampton City Council",
                    "https://www.southampton.gov.uk/media/zdglmnth/dialogic_reading.pdf",
                ),
            ],
        ),
    ],
)

add(
    pillar="reading",
    slug="again-again",
    featured=True,
    book="counting",
    title="\u201cAgain!\u201d is good for them",
    desc="Why reading the same book over and over helps toddlers learn words.",
    short="Say yes to the same book. In studies, children who heard the same stories again and again learned and remembered more new words.",
    sections=[
        {
            "h": "Why repeats work",
            "p": [
                "Each time through, a child already knows the story, so attention is free for the new words. Repeat readings also let them guess what comes next, which they love.",
            ],
        },
        {
            "h": "Make the fiftieth read fun for you",
            "points": [
                "Pause and let them say the next word.",
                "Change one word on purpose and let them catch you.",
                "Let them turn the pages and point.",
            ],
        },
    ],
    tonight="Read tonight's favorite book with one silly mistake, and wait for your toddler to shout \u201cNo!\u201d",
    why=[
        (
            "Three-year-olds who heard the same stories repeatedly learned and kept more new words.",
            [
                (
                    "Horst and colleagues, Frontiers in Psychology",
                    "https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2011.00017/full",
                ),
                ("University of Sussex", "https://www.sussex.ac.uk/broadcast/read/7041"),
            ],
        ),
        (
            "Hearing new words again and again during storybook reading helps young children learn them.",
            [
                (
                    "Horst, Frontiers review",
                    "https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2013.00149/pdf",
                ),
                (
                    "O'Fallon, Von Holzen and Newman, Journal of Speech, Language, and Hearing Research",
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC7229709/",
                ),
            ],
        ),
    ],
)

add(
    pillar="reading",
    slug="funny-voices",
    book="colors",
    title="Funny voices and the pause before POP!",
    desc="How voices and well-timed pauses bring a picture book to life.",
    short="Give each character a voice, and pause before a word your toddler knows so they can shout it. Both turn listening into joining in.",
    sections=[
        {
            "h": "Try this",
            "steps": [
                "Give each character a voice: a squeaky Squish, a deep Grandpa.",
                "Read loud and soft to match the story.",
                "Pause before a word they know and let them fill it in: \u201cSquish went...\u201d \u201cPOP!\u201d",
                "Add actions: clap, stomp, or hide your eyes on the page turn.",
            ],
        },
    ],
    tonight="Let your toddler pick a voice for you to use for one whole book.",
    why=[
        (
            "Use different voices and read with expression.",
            [
                ("Sesame Workshop", "https://sesameworkshop.org/resources/tips-reading-together/"),
                (
                    "Reading Is Fundamental",
                    "https://www.rif.org/sites/default/files/Support_Materials/TechniquestoEnhancetheRead-Aloud.pdf",
                ),
            ],
        ),
        (
            "Leave a blank and let the child complete the sentence.",
            [
                (
                    "Reading Rockets",
                    "https://www.readingrockets.org/topics/early-literacy-development/articles/dialogic-reading-effective-way-read-aloud-young-children",
                ),
                (
                    "Southampton City Council",
                    "https://www.southampton.gov.uk/media/zdglmnth/dialogic_reading.pdf",
                ),
            ],
        ),
    ],
)

add(
    pillar="reading",
    slug="serve-and-return",
    book="colors",
    title="Talk like tennis: serve and return",
    desc="The back-and-forth that builds a toddler's brain, in five easy steps.",
    short="When your toddler points, babbles or looks at something, that is a serve. Return it: look, name it, and give them a turn to answer.",
    sections=[
        {
            "h": "Five steps",
            "steps": [
                "Notice the serve: what are they looking at or pointing to?",
                "Return it with a smile, a word or a hug.",
                "Name it: \u201cThat's a big red truck!\u201d",
                "Take turns, and wait. Little ones need time to answer.",
                "Notice endings and beginnings: when they are done, follow their next interest.",
            ],
        },
    ],
    tonight="At bath time, name everything your toddler points to, and wait for them to point again.",
    why=[
        (
            "Serve and return interactions help build the developing brain.",
            [
                (
                    "Harvard Center on the Developing Child",
                    "https://developingchild.harvard.edu/resources/briefs/5-steps-for-brain-building-serve-and-return/",
                ),
                (
                    "First Things First",
                    "https://firstthingsfirst.org/first-things/baby-lets-talk-serve-and-return",
                ),
            ],
        ),
        (
            "The five steps: notice, return, name, take turns and wait, endings and beginnings.",
            [
                (
                    "Harvard Graduate School of Education",
                    "https://www.gse.harvard.edu/ideas/usable-knowledge/17/11/how-caregivers-can-boost-young-brains",
                ),
                ("Ohio Families Engage", "https://ohiofamiliesengage.osu.edu/?p=1469"),
            ],
        ),
    ],
)

add(
    pillar="reading",
    slug="old-photos",
    title="Looking at old photos together",
    desc="How \u201cremember when\u201d talk builds words and memory.",
    short="Look at old photos and talk about what happened, who was there and how it felt. Rich talk about the past builds words and memory.",
    sections=[
        {
            "h": "How to do it",
            "steps": [
                "Pick a photo of something you did together.",
                "Ask open questions: \u201cWhat did we see? Who was there?\u201d",
                "Add details, even if your toddler says little yet.",
                "Talk about feelings: \u201cYou laughed so hard!\u201d",
            ],
        },
    ],
    tonight="Look at one photo from today on your phone and tell the story of it together.",
    why=[
        (
            "Elaborative talk about the past helps children's language and memory.",
            [
                (
                    "Reese and colleagues, Association for Psychological Science",
                    "https://www.psychologicalscience.org/journals/current-directions/0963721416655100/",
                ),
                (
                    "Loyola University Chicago",
                    "https://www.luc.edu/childrensmemory/elaborative_conversation.shtml",
                ),
            ],
        ),
    ],
)

# ---------- Healthy habits ----------

add(
    pillar="health",
    slug="toothpaste-amount",
    featured=True,
    medical=True,
    printable="brushing",
    book="habits",
    title="Rice grain, then pea: how much toothpaste?",
    desc="The right amount of fluoride toothpaste for toddlers, and making brushing fun.",
    short="Under 3, a smear of fluoride toothpaste the size of a grain of rice. From 3 to 6, a pea-sized amount. Brush twice a day.",
    sections=[
        {
            "h": "Make brushing easier",
            "points": [
                "Brush after breakfast and before bed.",
                "Sing a song or use a timer for about two minutes.",
                "Let them brush first, then you check and finish.",
                "Put the toothpaste on yourself and keep the tube out of reach.",
            ],
        },
    ],
    tonight="Let your toddler brush a stuffed animal's teeth while you brush theirs.",
    why=[
        (
            "Rice-grain smear under 3, pea-sized from 3 to 6, twice a day.",
            [
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/healthy-living/oral-health/Pages/Toothbrushing-Tips-for-Young-Children.aspx",
                ),
                (
                    "HRSA",
                    "https://www.hrsa.gov/sites/default/files/hrsa/oral-health/brushing-your-childs-teeth.pdf",
                ),
            ],
        ),
        (
            "Sing or use a timer for two minutes; check their work.",
            [
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/healthy-living/oral-health/Pages/Let-the-Brushing-Games-Begin.aspx",
                ),
                (
                    "U.S. Army Public Health, dental consultants",
                    "https://www.army.mil/article/216941/brush_and_clean_in_between_to_build_a_healthy_smile",
                ),
            ],
        ),
    ],
)

add(
    pillar="health",
    slug="handwashing",
    medical=True,
    book="habits",
    title="Handwashing with a toddler",
    desc="Five simple steps, a 20-second song, and the times that matter most.",
    short="Wet, soap, scrub, rinse, dry. Scrub for about 20 seconds, the length of \u201cHappy Birthday\u201d sung twice, and wash together so your toddler can copy you.",
    sections=[
        {
            "h": "How to do it",
            "steps": [
                "Wet hands, add soap, and make lots of bubbles.",
                "Scrub backs, fronts, between fingers and under nails while you sing \u201cHappy Birthday\u201d twice.",
                "Rinse, then dry with a clean towel.",
                "Wash your hands at the same time. Toddlers learn by copying.",
                "A step stool helps small hands reach the water.",
            ],
        },
        {
            "h": "When to wash",
            "p": [
                "Before eating, and after the potty, a diaper change, playing with pets, blowing a nose, or playing outside.",
            ],
        },
    ],
    tonight="Before dinner tonight, wash hands side by side and sing \u201cHappy Birthday\u201d twice while you scrub.",
    why=[
        (
            "Scrub with soap for at least 20 seconds; singing \u201cHappy Birthday\u201d twice is an easy timer.",
            [
                ("CDC", "https://blogs.cdc.gov/publichealthmatters/?p=11847"),
                (
                    "AAP, HealthyChildren.org",
                    "https://healthychildren.org/English/health-issues/conditions/prevention/Pages/Hand-Washing-A-Powerful-Antidote-to-Illness.aspx",
                ),
            ],
        ),
        (
            "The steps are wet, lather, scrub, rinse and dry.",
            [
                ("CDC", "https://cdc.gov/clean-hands/prevention/index.html"),
                ("UNICEF", "https://www.unicef.org/parenting/health/how-to-teach-your-kids-handwashing"),
            ],
        ),
        (
            "Key times: before eating and after the bathroom, pets, or blowing a nose.",
            [
                (
                    "Nationwide Children\u2019s Hospital",
                    "https://www.nationwidechildrens.org/family-resources-education/family-resources-library/teaching-kids-to-wash-their-hands",
                ),
                ("CDC", "https://cdc.gov/clean-hands/prevention/index.html"),
            ],
        ),
        (
            "Young children learn handwashing by watching adults, so wash together.",
            [
                ("CDC", "https://blogs.cdc.gov/publichealthmatters/?p=11847"),
                ("Penn State Health", "https://thrive.psu.edu/blog/the-importance-of-handwashing-for-kids"),
            ],
        ),
    ],
)


add(
    pillar="health",
    slug="bath-time",
    book="bath",
    medical=True,
    title="Bath time with a toddler: safe, calm and fun",
    desc="Stay within reach, check the water, and use songs, toys and play to ease bath fears.",
    short="Stay in the room the whole time, keep the water warm and shallow, and make baths a game with a song and a few bath-only toys.",
    sections=[
        {
            "h": "Safety first",
            "steps": [
                "Stay within arm\u2019s reach the whole bath. If the doorbell rings, wrap your child in a towel and take them with you.",
                "Check the water with your wrist or elbow before they get in.",
                "Set your water heater to 120\u00b0F (49\u00b0C) or lower.",
                "Use a few inches of water, not a full tub.",
                "Empty the tub as soon as bath time is over.",
            ],
        },
        {
            "h": "When your toddler fights the bath",
            "steps": [
                "Take the fear seriously. Skip a night if they are very upset.",
                "Bathe a doll or toy truck in a bin of soapy water first, step by step.",
                "Keep a few toys just for the bath, like cups, squirters or bath crayons.",
                "Sing the same bath song each time, so they know what comes next.",
                "Lift them out before you pull the plug if the drain sound scares them.",
            ],
        },
    ],
    tonight="Pick one bath-only toy and one bath song tonight, and use them every bath this week.",
    why=[
        (
            "Never leave a young child alone in the bath, even for a moment; children can drown in a few inches of water.",
            [
                ("HealthyChildren.org (American Academy of Pediatrics)", "https://www.healthychildren.org/english/safety-prevention/at-home/pages/bathroom-safety.aspx"),
                ("MedlinePlus (U.S. National Library of Medicine)", "https://medlineplus.gov/ency/patientinstructions/000154.htm"),
            ],
        ),
        (
            "Set the water heater to 120\u00b0F or lower and test the water with your wrist or elbow.",
            [
                ("KidsHealth (Nemours)", "https://kidshealth.org/en/parents/water-safety-bathroom.html"),
                ("MedlinePlus (U.S. National Library of Medicine)", "https://medlineplus.gov/ency/patientinstructions/000020.htm"),
            ],
        ),
        (
            "Use only a few inches of water in the tub.",
            [
                ("Cleveland Clinic", "https://health.clevelandclinic.org/bath-safety-tips-for-your-child/"),
                ("HealthyChildren.org (American Academy of Pediatrics)", "https://healthychildren.org/English/safety-prevention/at-play/Pages/Infant-Water-Safety.aspx"),
            ],
        ),
        (
            "Empty the tub right after the bath.",
            [
                ("MedlinePlus (U.S. National Library of Medicine)", "https://medlineplus.gov/ency/patientinstructions/000154.htm"),
                ("HealthyChildren.org (American Academy of Pediatrics)", "https://www.healthychildren.org/english/safety-prevention/at-home/pages/bathroom-safety.aspx"),
            ],
        ),
        (
            "Take bath fears seriously, and use bath-only toys and a bath song or routine to help.",
            [
                ("Raising Children Network (Australia)", "https://raisingchildren.net.au/toddlers/health-daily-care/hygiene-bathing/fear-of-the-bath"),
                ("Lovevery", "https://lovevery.com/community/blog/child-development/what-to-do-when-your-toddler-is-scared-of-the-bath/"),
            ],
        ),
        (
            "Some toddlers fear the drain, so lift them out before the water goes down.",
            [
                ("Welsh Government, Parenting. Give it time", "https://www.gov.wales/parenting-give-it-time/guidance-and-advice/tricky-moments-and-behaviours/bath-time"),
                ("Romper", "https://www.romper.com/life/toddler-afraid-of-bath-why-theyre-suddenly-scared"),
            ],
        ),
    ],
)


add(
    pillar="health",
    slug="sneeze-elbow",
    medical=True,
    book="habits",
    title="Sneeze into your elbow",
    desc="Teaching toddlers to cover sneezes and coughs, and to wash hands after.",
    short="Teach sneezing into the elbow or a tissue, then washing hands. Toddlers learn it by watching you do it.",
    sections=[
        {
            "h": "How to teach it",
            "steps": [
                "Do it yourself, every time, and say what you are doing.",
                "Practice with a pretend sneeze: \u201cAh... ah... elbow!\u201d",
                "Wash hands after using a tissue.",
            ],
        },
    ],
    tonight="Have a pretend-sneeze contest. The loudest elbow sneeze wins.",
    why=[
        (
            "Teach cough and sneeze etiquette: elbow or tissue, then wash hands; children copy adults.",
            [
                (
                    "Mayo Clinic News Network",
                    "https://newsnetwork.mayoclinic.org/discussion/infectious-diseases-a-z-teach-your-kids-cough-etiquette/",
                ),
                (
                    "CDC, flu lessons for childhood programs",
                    "https://stacks.cdc.gov/view/cdc/25535/cdc_25535_DS1.pdf",
                ),
            ],
        ),
    ],
)

add(
    pillar="health",
    slug="screens",
    medical=True,
    book="colors",
    title="Screens: what pediatricians say",
    desc="Screen time guidance for ages 2 to 5, and simple swaps.",
    short="For ages 2 to 5, about one hour a day or less of good content, watched together when you can. No screens at meals or in the hour before bed.",
    sections=[
        {
            "h": "Easy swaps",
            "points": [
                "Keep a basket of books where the tablet usually sits.",
                "Watch with them and talk about what you see.",
                "Make meals and the bedroom screen-free.",
            ],
        },
    ],
    tonight="Swap one show for one book, and let your toddler choose the book.",
    why=[
        (
            "Ages 2 to 5: about one hour a day of high-quality content, ideally watched together.",
            [
                (
                    "Michigan Medicine on the AAP statement",
                    "https://www.michiganmedicine.org/childrens-health/aap-when-your-kids-should-and-shouldnt-use-digital-media",
                ),
                (
                    "Harvard Health",
                    "https://www.health.harvard.edu/blog/new-expert-recommendations-on-media-use-and-children-2016102510564",
                ),
            ],
        ),
        (
            "Ages 2 to 4: no more than one hour of sitting screen time a day, and less is better. For 1-year-olds, the WHO recommends none.",
            [
                (
                    "World Health Organization",
                    "https://www.who.int/news/item/24-04-2019-to-grow-up-healthy-children-need-to-sit-less-and-play-more",
                ),
                (
                    "Education Week",
                    "https://www.edweek.org/teaching-learning/world-health-organization-recommends-no-more-than-one-hour-of-screen-time-for-most-children-under-5/2019/04",
                ),
            ],
        ),
        (
            "Screens off at meals and for an hour before bed.",
            [
                (
                    "Michigan Medicine on the AAP statement",
                    "https://www.michiganmedicine.org/childrens-health/aap-when-your-kids-should-and-shouldnt-use-digital-media",
                ),
                (
                    "Harvard Health",
                    "https://www.health.harvard.edu/blog/new-expert-recommendations-on-media-use-and-children-2016102510564",
                ),
            ],
        ),
    ],
)

# ---------- Play and learning ----------

add(
    pillar="play",
    slug="scribbles",
    book="coloring",
    title="Scribbles are early writing",
    desc="Why scribbling matters, and the one question that turns a drawing into words.",
    short="Scribbles are early writing. Ask \u201cTell me about your picture,\u201d then write down exactly what your child says.",
    sections=[
        {
            "h": "How to help",
            "points": [
                "Offer chunky crayons; they are easiest for small hands.",
                "Big, scribbly lines come before small, careful ones. Wobbly is perfect.",
                "Write their words on the picture so they see talk turn into print.",
            ],
        },
    ],
    tonight="Ask your toddler to tell you about one scribble, and write their story on the back.",
    why=[
        (
            "Scribbles are early writing; ask about the picture and write down their words.",
            [
                (
                    "Raising Children Network",
                    "https://raisingchildren.net.au/guides/activity-guides/drawing,-scribbling-and-writing-activities-for-children-3-6-years",
                ),
                (
                    "Penn State Better Kid Care",
                    "https://aese.psu.edu/programs/betterkidcare/early-care/tip-pages/all/scribbles-have-meaning",
                ),
            ],
        ),
        (
            "Writing down a child's words shows that talk can become print.",
            [
                (
                    "Nemours Reading BrightStart",
                    "https://www.nemours.org/reading-brightstart/at-home-activities/24-to-35-months/tell-me-about-it.html",
                ),
                (
                    "Illinois Early Learning Project",
                    "https://ieltesting.web.illinois.edu/tipsheets/drawing/",
                ),
            ],
        ),
        (
            "Chunky crayons and big lines first.",
            [
                (
                    "ZERO TO THREE",
                    "https://www.zerotothree.org/resource/learning-to-write-and-draw/",
                ),
                (
                    "Raising Children Network",
                    "https://raisingchildren.net.au/guides/activity-guides/drawing,-scribbling-and-writing-activities-for-children-3-6-years",
                ),
            ],
        ),
    ],
)

add(
    pillar="play",
    slug="finger-tracing",
    book="activity",
    title="Trace with a finger first",
    desc="An easy step before crayons for mazes, paths and shapes.",
    short="Trace the path with a finger first, then with a crayon. The finger is easier and practices the same move.",
    sections=[
        {
            "h": "Try it",
            "steps": [
                "Run your finger along the path while your child watches.",
                "Let them trace it with their finger. Guide their hand if needed.",
                "Then trace with a crayon.",
                "Start with big shapes and wavy roads, then smaller ones.",
            ],
        },
    ],
    tonight="Draw a wavy road on paper and let a toy car drive it with your toddler's finger.",
    why=[
        (
            "Trace with a finger, then with a pencil or crayon.",
            [
                (
                    "Royal Children's Hospital Melbourne",
                    "https://www.rch.org.au/uploadedfiles/main/content/ot/infosheet_h.pdf",
                ),
                (
                    "Trafford Children's Therapy Service, NHS",
                    "https://mft.nhs.uk/app/uploads/2019/09/early-years-getting-ready-to-write.pdf",
                ),
            ],
        ),
    ],
)

add(
    pillar="play",
    slug="shapes",
    book="shapes",
    title="Shapes are everywhere",
    desc="Easy ways to find, name and play with shapes, and why it helps early math.",
    short="Point out shapes in everyday things and name them. Puzzles, blocks and shape sorters add the spatial practice that connects to later math.",
    sections=[
        {
            "h": "Easy ways to play",
            "steps": [
                "Play shape I Spy: \u201cI spy a circle. The clock!\u201d",
                "Name the shape when your toddler points: \u201cYes, the window is a square.\u201d",
                "Put out a shape sorter, a simple puzzle or blocks, and play alongside.",
                "Use shape and place words: corner, side, round, on, under, next to.",
            ],
        },
    ],
    tonight="At dinner, find one circle and one square on the table and name them together.",
    why=[
        (
            "Pointing out and naming shapes in everyday objects helps young children learn them.",
            [
                ("ZERO TO THREE", "https://zerotothree.org/resource/shape-i-spy"),
                ("NAEYC", "https://www.naeyc.org/node/1053"),
            ],
        ),
        (
            "Puzzles, blocks and shape sorters build spatial skills, which are linked to later math.",
            [
                ("Stanford DREME Network", "https://dreme.stanford.edu/news/why-and-what-spatial-relations"),
                ("Verdine et al., PMC", "https://pmc.ncbi.nlm.nih.gov/articles/PMC6289199/"),
            ],
        ),
        (
            "Hearing words for shapes, sizes and places helps toddlers build spatial reasoning.",
            [
                (
                    "Head Start ECLKC",
                    "https://headstart.gov/school-readiness/effective-practice-guides/geometry-spatial-sense-do",
                ),
                (
                    "University of Oklahoma Outreach, Early Learning Quick Assessments",
                    "https://outreach.ou.edu/Educational-Services/PreK-12-Education/Early-Learning-Quick-Assessments-ELQA/For-Parents/Pre-K/Geometry",
                ),
            ],
        ),
    ],
)


add(
    pillar="play",
    slug="math-everywhere",
    book="counting",
    title="Math is everywhere",
    desc="Why early number skills matter, and easy ways to count through the day.",
    short="Early math matters. In six large studies, math skills at school entry predicted later school achievement better than reading or attention skills.",
    sections=[
        {
            "h": "Everyday math",
            "points": [
                "Count the stairs on the way up.",
                "Compare: \u201cWhich cup is bigger?\u201d",
                "Spot shapes: round plates, square windows.",
                "Sort laundry by color or size.",
            ],
        },
    ],
    tonight="Count the bubbles before they pop in the bath, up to five.",
    why=[
        (
            "School-entry math, reading and attention skills are the strongest predictors of later achievement; math had the most predictive power.",
            [
                (
                    "Duncan and colleagues, Developmental Psychology",
                    "https://pubmed.ncbi.nlm.nih.gov/18020822/",
                ),
                ("American Psychological Association", "https://www.apa.org/monitor/jan08/prek"),
            ],
        ),
    ],
)

add(
    pillar="play",
    slug="active-play",
    title="Three hours of active play",
    desc="How much toddlers should move each day, and easy ways to get there.",
    short="Children aged 1 to 4 should get at least three hours of active play a day, spread out. From age 3, an hour of it should get them puffing. Every hop, wiggle and spin counts.",
    sections=[
        {
            "h": "Easy ways to move",
            "points": [
                "Dance parties while dinner cooks.",
                "Walk part of the way instead of riding in the stroller.",
                "Play animal moves: hop like a bunny, stomp like a dinosaur.",
            ],
        },
    ],
    tonight="Play \u201cSquish says\u201d: Squish says jump! Squish says spin!",
    why=[
        (
            "Ages 1 to 4: at least 180 minutes of physical activity a day.",
            [
                (
                    "World Health Organization guidelines",
                    "https://www.ncbi.nlm.nih.gov/books/NBK541173/",
                ),
                (
                    "NHS",
                    "https://www.nhs.uk/live-well/exercise/physical-activity-guidelines-children-under-five-years/",
                ),
            ],
        ),
    ],
)

# ---------- Holidays and seasons ----------

add(
    pillar="holidays",
    slug="easter-eggs-safe",
    title="Easter eggs without choking hazards",
    desc="Safer egg fillers for little ones under 3.",
    short="For children under 3, fill eggs with stickers or other big items instead of jelly beans, hard candies or tiny toys, which are choking hazards.",
    sections=[
        {
            "h": "Safer fillers",
            "points": [
                "Stickers and temporary tattoos.",
                "A crayon or two.",
                "Notes with a silly job: \u201cHop like a bunny!\u201d",
            ],
        },
        {
            "h": "During the hunt",
            "p": [
                "Keep little ones in sight the whole time, and check what ends up in their basket.",
            ],
        },
    ],
    tonight="Hide three plastic eggs around the living room and let your toddler find them with hot and cold clues.",
    why=[
        (
            "Small toys, jelly beans, hard candies and gum are choking hazards for young children; keep them in sight.",
            [
                (
                    "Avera Health",
                    "https://www.avera.org/balance/childrens-health/make-safety-part-of-the-fun-of-easter-celebrations/",
                ),
                (
                    "Happiest Baby",
                    "https://www.happiestbaby.com/blogs/toddler/no-candy-easter-ideas",
                ),
            ],
        ),
    ],
)

add(
    pillar="holidays",
    slug="halloween-candy",
    book="halloween",
    title="Halloween candy: sort it at home",
    desc="Checking treats safely, and what to set aside for little ones.",
    short="Wait until you get home to sort the treats together. For children under 3, set aside hard candies, gum, small candies and tiny toys, which are choking hazards.",
    sections=[
        {
            "h": "At home",
            "steps": [
                "Eat a good meal before you go, so there is less snacking on the way.",
                "Sort everything at the table together.",
                "Throw away anything unwrapped or open.",
                "Set aside hard candy, gum, nuts and small pieces for little ones.",
            ],
        },
    ],
    tonight="Practice trick-or-treat at home: knock on the bedroom door and say \u201cTrick or treat!\u201d",
    why=[
        (
            "Sort and check treats at home before eating; throw away unwrapped items.",
            [
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/safety-prevention/all-around/Pages/Halloween-Safety-Tips.aspx",
                ),
                (
                    "Ascension",
                    "https://healthcare.ascension.org/blog/2026/10/halloween-candy-safety",
                ),
            ],
        ),
        (
            "Hard candy, gum, nuts and small toys can be choking hazards for young children.",
            [
                (
                    "Ascension",
                    "https://healthcare.ascension.org/blog/2026/10/halloween-candy-safety",
                ),
                (
                    "AAP, HealthyChildren.org",
                    "https://www.healthychildren.org/English/safety-prevention/all-around/Pages/Halloween-Safety-Tips.aspx",
                ),
            ],
        ),
    ],
)

add(
    pillar="holidays",
    slug="small-thanks",
    book="thanksgiving",
    title="Small thanks: teaching gratitude",
    desc="Why modeling thanks works better than prompting \u201cWhat do you say?\u201d",
    short="Model it. Say what you are thankful for out loud and point out kind acts. That builds gratitude better than reminders to say thank you.",
    sections=[
        {
            "h": "Try this",
            "points": [
                "Say your own thank-yous out loud, and why.",
                "Notice kindness: \u201cGrandma made your favorite soup. That was kind.\u201d",
                "At dinner or bedtime, share one good thing from the day.",
                "Make a card together and talk about who will get it.",
            ],
        },
    ],
    tonight="At bedtime, each of you name one thing that made you smile today.",
    why=[
        (
            "Help children notice kind acts and model gratitude, rather than relying on reminders.",
            [
                (
                    "American Psychological Association",
                    "https://www.apa.org/topics/parenting/cultivating-gratitude-kids",
                ),
                (
                    "Michigan State University Extension",
                    "https://www.canr.msu.edu/news/teaching_an_attitude_of_gratitude_to_young_children",
                ),
            ],
        ),
        (
            "Share good things from the day as a family routine.",
            [
                (
                    "Greater Good Science Center",
                    "https://greatergood.berkeley.edu/article/item/how_to_foster_little_moments_of_gratitude_with_your_kids",
                ),
                (
                    "American Academy of Pediatrics (HealthyChildren.org)",
                    "https://www.healthychildren.org/English/healthy-living/emotional-wellness/Building-Resilience/Pages/How-to-Practice-Gratitude.aspx",
                ),
            ],
        ),
    ],
)
