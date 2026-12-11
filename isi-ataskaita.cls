% =============================================================================
%  isi-ataskaita.cls
%  VU MIF – Informacinių sistemų inžinerijos (ISI) studijų programos rašto darbų
%  (praktikos / laboratorinių / namų darbų ataskaitų) klasė.
%  Sukurta pagal „Ataskaita v1.0 šablonas.dotx“.
%
%  Reikalinga: XeLaTeX ir failas logo-vu.png (titulinio lapo logotipas).
% =============================================================================
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{isi-ataskaita}[2026/11/15 VU MIF ISI ataskaitos klasė]

\ifdefined\XeTeXversion\else
  \ClassError{isi-ataskaita}{Reikia XeLaTeX}{Kompiliuokite su XeLaTeX (Overleaf: Menu -> Compiler -> XeLaTeX).}
\fi

\LoadClass[12pt,a4paper]{article}

% ------------------------------------------------------------------ Šriftai --
% Pirmenybė teikiama „Times New Roman“ / „Arial“ / „Courier New“; jei jų nėra,
% naudojami metriškai suderinami „Liberation“, o galiausiai – TeX Gyre šriftai.
\usepackage{fontspec}
\defaultfontfeatures{Ligatures=TeX}
\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}
  {\IfFontExistsTF{Liberation Serif}{\setmainfont{Liberation Serif}}{\setmainfont{TeX Gyre Termes}}}
\IfFontExistsTF{Arial}{\setsansfont{Arial}}
  {\IfFontExistsTF{Liberation Sans}{\setsansfont{Liberation Sans}}{\setsansfont{TeX Gyre Heros}}}
\IfFontExistsTF{Courier New}{\setmonofont{Courier New}}
  {\IfFontExistsTF{Liberation Mono}{\setmonofont{Liberation Mono}}{\setmonofont{TeX Gyre Cursor}}}
\usepackage{booktabs}
\usepackage{polyglossia}
\setdefaultlanguage{lithuanian}
\usepackage{float}
\usepackage{amsmath}
% Formulėms – Times tipo matematikos šriftas, jei yra; kitaip standartinis.
\IfFontExistsTF{TeX Gyre Termes Math}{\usepackage{unicode-math}\setmathfont{TeX Gyre Termes Math}}{}

% ------------------------------------------------------- Puslapio parametrai --
% A4; paraštės: viršuje 1,8 cm, dešinėje 1,8 cm, apačioje 1,8 cm, kairėje 2,8 cm.
% Apatinė paraštė šiek tiek padidinta (1,95 cm), nes puslapio numeris „Word“ šablone
% yra poraštėje, kuri užima vietą virš 1,8 cm paraštės.
\usepackage[a4paper,top=1.8cm,height=735.6pt,left=2.8cm,right=1.8cm,
            nohead,nofoot,footskip=14pt]{geometry}

% --------------------------------------------------- Teksto pastraipos (ISI_Tekstas) --
% 12 pt Times New Roman, lygiuota abiem kraštais, 3 pt tarpas po pastraipos,
% pirmos eilutės įtrauka 1 cm, eilučių tarpas 1,2.
\linespread{1.142}            % 14,5 pt × 1,142 ≈ 16,6 pt = 1,2 × TNR eilutė
\setlength{\parindent}{1cm}
\setlength{\parskip}{3pt}
\setlength{\topskip}{11.3pt}
\usepackage{indentfirst}      % įtrauka ir po antraščių (kaip „ISI_Tekstas“)
\raggedbottom
% Pastraipa po sąrašo visada prasideda nauja pastraipa su įtrauka (kaip „ISI_Tekstas“).
\let\@doendpe\@empty
\AtBeginDocument{\frenchspacing}  % vienodi tarpai po skyrybos ženklų (kaip „Word“)
\setlength{\emergencystretch}{6em}   % Word nekelia žodžių – tarpai tempiami, kad nebūtų „Overfull“

% ------------------------------------------------------------------ Spalvos --
\usepackage{xcolor}
\definecolor{isilink}{HTML}{0563C1}

% -------------------------------------------------------------- Nuorodos --
% Nuorodos – mėlynos (kaip „Word“). Pabraukimą galima įjungti įkėlus paketą ulem:
%   \usepackage[normalem]{ulem}   ir   \renewcommand{\isiul}[1]{\uline{#1}}
\newcommand{\isiul}[1]{#1}
\usepackage[unicode,colorlinks=true,linkcolor=black,urlcolor=isilink,citecolor=black,
            pdftitle={Ataskaita},pdfauthor={}]{hyperref}
\urlstyle{same}
\newcommand{\isiurl}[1]{\href{#1}{\isiul{\nolinkurl{#1}}}}

% ----------------------------------------------------------- Antraštės --
% ISI_Antraštė_1  (skyrius)      – Arial 14 pt, didžiosios, pastorintas, 12 pt po; naujas puslapis
% ISI_Antraštė_2  (poskyris)     – Arial 14 pt, pastorintas, 12 pt prieš, 6 pt po
% ISI_Antraštė_3  (skyrelis)     – Arial 12 pt, pastorintas, 12 pt prieš, 6 pt po
% \section*{...}  (ISI_Antraštė_1.0) – nenumeruotas skyrius („Santrauka“, „Literatūra“, priedai)
\usepackage{titlesec}
\usepackage{etoolbox}
\pretocmd{\section}{\clearpage}{}{}       % kiekvienas skyrius – naujame puslapyje
\titleformat{\section}[hang]
  {\sffamily\bfseries\fontsize{14}{14}\selectfont}
  {\makebox[0.75cm][l]{\thesection.}}{0pt}{\MakeUppercase}
\titleformat{\subsection}[hang]
  {\sffamily\bfseries\fontsize{14}{14}\selectfont}
  {\makebox[1cm][l]{\thesubsection.}}{0pt}{}
\titleformat{\subsubsection}[hang]
  {\sffamily\bfseries\fontsize{12}{12}\selectfont}
  {\makebox[1.25cm][l]{\thesubsubsection.}}{0pt}{}
\titlespacing*{\section}{0.25cm}{0pt}{8.1pt}
\titlespacing*{\subsection}{0.5cm}{11.5pt}{4pt}
\titlespacing*{\subsubsection}{0.75cm}{12pt}{1.3pt}
\renewcommand{\thesubsubsection}{\thesubsection.\arabic{subsubsection}}

% ----------------------------------------------------------------- Sąrašai --
% ISI_Sąrašas: ženkliukas 1 cm, tekstas 1,75 cm nuo paraštės, be tarpų tarp punktų.
\usepackage{enumitem}
\setlist[itemize,1]{label=\textbullet,leftmargin=1.75cm,labelindent=0pt,labelwidth=0.75cm,
  labelsep=0pt,itemindent=0pt,align=left,topsep=3pt,partopsep=0pt,parsep=0pt,itemsep=0pt,
  before=\vspace{1.5pt}\setlength{\parskip}{0pt}\linespread{1.047}\selectfont,after=\vspace{-4.3pt}}
% ISI_Sąrašas_num – numeruotas sąrašas
\setlist[enumerate,1]{label=\arabic*.,leftmargin=1.75cm,labelindent=0pt,labelwidth=0.75cm,
  labelsep=0pt,align=left,topsep=3pt,partopsep=0pt,parsep=0pt,itemsep=0pt,
  before=\vspace{1.5pt}\setlength{\parskip}{0pt}\linespread{1.047}\selectfont,after=\vspace{-4.3pt}}

\setlist[enumerate,2]{
    label=\arabic{enumi}.\arabic*.,
    ref=\arabic{enumi}.\arabic*,
    leftmargin=0.5cm,
    labelsep=0pt
}

\setlist[enumerate,3]{
    label=\arabic{enumi}.\arabic{enumii}.\arabic*.,
    ref=\arabic{enumi}.\arabic{enumii}.\arabic*,
    leftmargin=1cm,
    labelsep=0pt
}

% ------------------------------------------------ Iliustracijos ir lentelės --
% Numeracija: skyriaus nr. + eilės nr. skyriuje (pvz., 3.1).
\usepackage{graphicx}
\usepackage{array}
\usepackage{caption}
\numberwithin{figure}{section}
\numberwithin{table}{section}
\numberwithin{equation}{section}
\DeclareCaptionLabelFormat{isi}{#2~#1}
\DeclareCaptionFont{isi}{\fontsize{11}{12.65}\selectfont}
\captionsetup{labelformat=isi,font=isi}
% Paveikslas: centruotas, pavadinimas apačioje („3.1 pav. Pavadinimas“).
\captionsetup[figure]{name=pav.,labelsep=space,justification=centering,skip=6pt}
% Lentelė: pavadinimas viršuje, kairėje („3.1 lentelė. Pavadinimas“).
\captionsetup[table]{name=lentelė,position=top,labelsep=period,justification=raggedright,
  singlelinecheck=false,skip=4pt,margin={1.95cm,0pt}}
\setlength{\arrayrulewidth}{0.5pt}
\setlength{\tabcolsep}{0.19cm}
% Lentelės duomenys – 11 pt, centruoti; antraštinė eilutė pastorinta.
\newcolumntype{C}{>{\centering\arraybackslash}p{2.744cm}}
\newcommand{\isitablefont}{\fontsize{11}{15.2}\selectfont\linespread{1}}

% ---------------------------------------------------- Programinis kodas (ISI_Kodas) --
% 9 pt „Courier New“, be tarpų tarp pastraipų. Naudojimas: \begin{isikodas} ... \end{isikodas}
\usepackage{fancyvrb}
\DefineVerbatimEnvironment{isikodas}{Verbatim}
  {fontsize=\fontsize{9}{10.5}\selectfont,xleftmargin=0pt}

% -------------------------------------------------------- Puslapių numeriai --
% Numeris – puslapio apačioje, centre; titulinis lapas be numerio.
\usepackage{fancyhdr}
\fancypagestyle{plain}{\fancyhf{}\renewcommand{\headrulewidth}{0pt}%
  \fancyfoot[C]{\sffamily\fontsize{11}{13}\selectfont\thepage}}
\pagestyle{plain}

% ------------------------------------------------------ Titulinio lapo duomenys --
% Nustatomi pagrindiniame faile, pvz.:  \autorius{Vardenis Pavardenis}
\newcommand{\darbopavadinimas}[1]{\gdef\isi@pavadinimas{#1}}
\newcommand{\darbotipas}[1]{\gdef\isi@tipas{#1}}
% Autoriai: \autorius{Vardas Pavardė}{el. paštas} – kviesti po kartą kiekvienam autoriui.
\let\isi@autoriai\@empty
\newcommand{\autorius}[2]{\g@addto@macro\isi@autoriai{\isi@autorius{#1}{#2}}}
\newif\ifisi@pirmas
\newcommand{\vertintojas}[1]{\gdef\isi@vertintojas{#1}}
\newcommand{\miestas}[1]{\gdef\isi@miestas{#1}}
\newcommand{\metai}[1]{\gdef\isi@metai{#1}}
\darbopavadinimas{Darbo pavadinimas}
\darbotipas{Praktinio / Laboratorinio / Namų darbo ataskaita}
\vertintojas{pareigos Vardenis Pavardenis}
\miestas{Vilnius}
\metai{\number\year}

% Vieno autoriaus blokas titulinio lapo viduje (pirmas autorius – su užrašu „Atliko:“).
\newcommand{\isi@autorius}[2]{%
  \ifisi@pirmas\vspace{10pt}\else Atliko: \isi@pirmastrue\fi
  #1\par\vspace{6pt}
  VU el. p.: #2\par}

\newcommand{\isititlepage}{%
  \thispagestyle{empty}%
  \isi@pirmasfalse
  \begingroup
  \sffamily\linespread{1.079}\fontsize{11}{12.65}\selectfont
  \setlength{\parindent}{0pt}\setlength{\parskip}{0pt}%
  \centering
  \includegraphics[width=2.44cm]{logo-vu.png}\par
  \vspace{7.8pt}
  VILNIAUS UNIVERSITETAS\par
  MATEMATIKOS IR INFORMATIKOS FAKULTETAS\par
  INFORMACINIŲ SISTEMŲ INŽINERIJOS STUDIJŲ PROGRAMA\par
  \vspace{200pt}%
  {\bfseries\fontsize{14}{16.1}\selectfont\isi@pavadinimas\par}%
  \vspace{22.3pt}%
  \isi@tipas\par
  \vspace{102.4pt}%
  \raggedright\hspace*{8cm}\begin{minipage}[t]{\dimexpr\textwidth-8cm\relax}
    \raggedright
    \ifx\isi@autoriai\@empty
      \isi@autorius{Vardenis Pavardenis}{vardenis.pavardenis@mif.stud.vu.lt}%
    \else
      \isi@autoriai
    \fi
    \vspace{30.2pt}
    Vadovas: \isi@vertintojas\par
  \end{minipage}\par
  \vfill
  \centering
  {\fontsize{10}{11.5}\selectfont \isi@miestas\par\vspace{3pt}\isi@metai\par}%
  \vspace{5.4pt}\nointerlineskip\null
  \endgroup
  \clearpage
  % Šablone pagrindinės dalies numeracija prasideda nuo 3 (2 psl. skirtas turiniui / santraukai).
  \setcounter{page}{2}%
}

\usepackage{rotating}