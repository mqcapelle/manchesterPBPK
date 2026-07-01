### MAIN - simulated PBPK-ACAT coupled model

### parse command-line arguments
args   <- commandArgs(trailingOnly = TRUE)
weight <- if (length(args) >= 1) as.numeric(args[1]) else 73.0   # default: male ref weight
path   <- if (length(args) >= 2) args[2] else "output/results.csv"

### load libraries & functions
library(readxl)
library(rxode2)
library(magrittr)

source("./r/functions/import_param.R")
source("./r/functions/PBPK_model_rxode.R")

### define drug parameters -----------------------------------------------------------------------------------------
# notes:
#     - diffusion coefficient (Diff) and effective thickness of the hydrodynamic diffusion layer are caculated in getPBPKParam function
#     - types: 0 neutral | 1 acid | 2 base

### parameters related to the molecule
# mw     [g/mol]   molecular weight
# type   flag      0 neutral | 1 acid | 2 base
# Pow    [adim]    octanole to water partition coefficient
# Dvow   [adim]    olive oil to water partition coefficient      - generally this parameter is derived from the logP
# Dvow_s [adim]    corrected oil to water partition coefficient  - generally it is derived from logDov
# fup    [adim]    fraction unbound in plasma
# fut    [adim]    fraction unbound in tissues                   - used to calculate the partition coefficients, derived from fup
# BP     [adim]    blood to plasma ratio
# pKa    [adim]
mw     <- 300
type   <- 0
logPow <- 1
fup    <- 0.1
BP     <- 0.5
pKa    <- 7

# derive the other molecular parameters (*1)
# Handerson Hasselback equation
fut     <- 1/( 1 + 0.5*(1-fup)/fup )
logDvow <- 1.115 * logPow - 1.35
pH.tiss <- 7.4                         # HP, see (*1)
if(type==1){
  logDvow_s <- logDvow - log10(1 + 10^(pH.tiss - pKa))
}else if(type==2){
  logDvow_s <- logDvow - log10(1 + 10^(-pH.tiss + pKa))
}else{
  logDvow_s <- logDvow
}

### formulation related parameters
# r      [um]      radius of the particle size of the formulation
# rho    [g/L]     density of the formulation
# Csint  [mg/L]    intrinsic solubility
# Peff   [cm/h]    effective permeability across gut wall
r     <- 2.5
rho   <- 1000
Csint <- 100

# if you have the water solubility and the pH of the solvent, you can derive the intrinsic solubility
Csw <- 100
pHw <- 6
if(type==1){
  Csint_w <- Csw / (1 + 10^(pHw - pKa))
}else if(type==2){
  Csint_w <- Csw / (1 + 10^(-pHw + pKa))
}else{
  Csint_w <- Csw
}
# Csint <- Csint_w  # uncomment if you have water solubility!



# FOR humans: from Papp to Peff, regression!! must be in 10^-4 cm/s (*2)
# FOR mice:   consider to use directly the caco2 permeability... must be in 10^-4 cm/s 
Peff_caco2  <- 1000  # [10^-4 cm/s]
logPeff     <- 0.4926 * log10(Peff_caco2) - 0.1454
Peff        <- 10^(logPeff) * 10^-4 * 3600

### clearances
# CLh    [L/h]     intrinsic hepatic clearance
# CLr    [L/h]     intrinsic renal clearance
# CLent  [L/h]     enterocyte clerance
CLh   <- 10
CLr   <- 10
CLent <- 0

### choose partition coefficients
# "PT"    - Poulin & Theil
# "bere"  - Berezhkovsky
type_part_coeff <- "PT"

### build parameters vector
param_drug = c(Pow    = 10^(logPow),
               Dvow   = 10^(logDvow),
               Dvow_s = 10^(logDvow_s),
               fup    = fup,
               fut    = fut,
               BP     = BP,
               CLh    = CLh,
               CLr    = CLr,
               CLent  = CLent,
               Peff   = Peff,
               r      = r,
               mw     = mw,
               rho    = rho,
               Csint  = Csint,
               pKa    = pKa,
               type   = type
)

# load PBPK parameters
specie          <- "human"
sex             <- "female"
if(specie=="human"){
  if(sex=="female"){
    filename <- "./data/PBPK_parameters/2021_02_27_pbpk_parameters_human_female.xlsx"
  }else{
    filename <- "./data/PBPK_parameters/2021_02_27_pbpk_parameters_human_male.xlsx"
  }
}

param.PBPK                     <- getPBPKParam(filename, param_drug, type_part_coeff, specie)
ref_weight                     <- param.PBPK$general_p["weight"]  # reference weight in the PBPK parameters file
param.PBPK$general_p["weight"] <- weight   # <-- inject weight here, before reorganizeParam
# Scale the organ volumes and blood flows according to the weight
# For now we use a simple allometric scaling with an exponent of 0.75 for blood flows and 1 for organ volumes
# but this can be refined based on specific organ scaling relationships
param.PBPK$organ_w <- param.PBPK$organ_w * (weight / ref_weight)
param.PBPK$organ_v <- param.PBPK$organ_v * (weight / ref_weight)
param.PBPK$organ_bf <- param.PBPK$organ_bf * (weight / ref_weight)^0.75

param.PBPK$ACAT_v_lum <- param.PBPK$ACAT_v_lum * (weight / ref_weight)   # luminal volumes
param.PBPK$ACAT_v_ent <- param.PBPK$ACAT_v_ent * (weight / ref_weight)   # enterocyte volumes

# Check mass conservation
bf_peripheral <- sum(param.PBPK$organ_bf[c("brain","heart","kidneys","bone","muscle",
                                            "skin","fat","stomach","spleen","pancreas",
                                            "gut","liver")])
stopifnot(isTRUE(all.equal(bf_peripheral, param.PBPK$organ_bf["venous_blood"])))

param.PBPK.rxode <- reorganizeParam.rxode(param.PBPK)
comp.names       <- c(param.PBPK$comp_PBPK_names, param.PBPK$comp_ACAT_names)
names.PBPK       <- param.PBPK$comp_PBPK_names
names.ACAT       <- param.PBPK$comp_ACAT_names
lo               <- length(comp.names)

param.rxode <- c(param.PBPK.rxode, param_drug)

# add glomerular fraction rate (1 yes | 0 no)
param.rxode["GFR_flag"] <- 1

### simulate baseline only
inits <- c()
ev <- eventTable(amount.units="mg", time.units="hr") |>
  add.dosing(dose=as.double(10), dosing.to="stomach_s", nbr.doses=6, dosing.interval=12) |>
  add.sampling(seq(0, 3*24, by=0.01))

result <- PBPK.ACAT |> rxSolve(param.rxode, ev, inits)

### save to csv
dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
write.csv(as.data.frame(result), path, row.names = FALSE)

cat("Saved results to:", path, "\n")