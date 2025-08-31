package org.example.ml.linear_regression;

import org.apache.log4j.Level;
import org.apache.log4j.Logger;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import static org.apache.spark.sql.functions.col;

public class HousePriceFeatureSelection {
  public static void main(String[] args) {
    Logger.getLogger("org.apache").setLevel(Level.WARN);
    SparkSession spark = SparkSession
       .builder()
       .appName("House Price Analysis")
       .master("local[*]")
       .getOrCreate();

    Dataset<Row> ds = spark.read().option("header", true).option("inferSchema", "true")
       .csv("src/main/resources/kc_house_data.csv");
    ds.show();
    ds.printSchema();
    ds.describe().show();

    ds = ds.drop("id", "date", "waterfront", "view", "condition", "grade", "yr_renovated", "zipcode", "lat", "long");
    for(String col : ds.columns()) {
      System.out.println("relation between price and " + col);
      System.out.println(ds.stat().corr("price", col));
    }

    System.out.println("------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------");
    ds = ds.drop("sqft_lot", "sqft_lot15", "yr_built", "sqft_living15");

    for(String col1 : ds.columns()) {
      for(String col : ds.columns()) {
        System.out.println("relation between " + col1 + " and " + col);
        System.out.println(ds.stat().corr(col1, col));
      }
    }
  }
}
